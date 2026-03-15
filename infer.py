# infer_and_sort.py
# -*- coding: utf-8 -*-
"""
自動分類整個資料夾並直接移動原檔：
- 圖片：直接推論
- 影片（.mp4）：抽 K 幀（首/中/尾；或均勻）逐幀推論 → 多數決，最後「移動原 mp4」
- 目標資料夾：<root>/<預測類別>/（允許覆蓋、不改名）
- 輸出：predictions.csv；錯誤記到 <root>/errors.log

依賴：torch, open_clip_torch, pillow, opencv-python, numpy, scikit-learn
需要：utils_media.py、artifacts/ 中的 classifier.pkl、label2id.json、clip_name.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from utils import (
    DEFAULT_IMAGE_EXTS,
    DEFAULT_VIDEO_EXTS,
    ensure_dir,
    ensure_standard_subdirs,
    list_media_files,
    is_image,
    is_video,
    load_openclip,
    embed_pil_images_in_batches,
    load_image_rgb,
    extract_keyframes_mp4,
    safe_move,
    log_error,
)

# ---------------- CLI ----------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Infer a folder and directly move original files into 6 class subfolders.")
    p.add_argument("--root", type=str, required=True, help="要分類的資料夾（預設只掃描最上層，不遞迴）")
    p.add_argument("--artifacts", type=str, default="./artifacts", help="包含 classifier.pkl / label2id.json / clip_name.txt 的目錄")
    p.add_argument("--batch_size", type=int, default=64, help="OpenCLIP 前向批次大小")
    p.add_argument("--device", type=str, default="cpu", help="裝置，預設 cpu")
    p.add_argument("--keyframes", type=int, default=3, help="每支影片抽幀數（建議 3）")
    p.add_argument("--overwrite", action="store_true", help="存在同名檔時覆蓋（預設關閉；加上此旗標為開啟）")
    p.add_argument("--dry_run", action="store_true", help="只產生 CSV，不移動檔案")
    p.add_argument("--recursive", action="store_true", help="是否遞迴掃描（預設否；一般不建議以免掃到目標子資料夾）")
    p.add_argument("--image_exts", type=str, default=",".join(sorted(DEFAULT_IMAGE_EXTS)),
                   help="影像副檔名白名單（逗號分隔）")
    p.add_argument("--video_exts", type=str, default=",".join(sorted(DEFAULT_VIDEO_EXTS)),
                   help="影片副檔名白名單（逗號分隔）")
    p.add_argument("--csv_out", type=str, default="./predictions.csv", help="推論紀錄輸出路徑")
    return p.parse_args()


# ---------------- 輔助 ----------------
def _load_artifacts(art_dir: Path):
    # label2id
    with (art_dir / "label2id.json").open("r", encoding="utf-8") as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}

    # clip name
    clip_line = (art_dir / "clip_name.txt").read_text(encoding="utf-8").strip()
    if "::" in clip_line:
        clip_name, pretrained = clip_line.split("::", 1)
    else:
        clip_name, pretrained = clip_line, "laion2b_s34b_b79k"

    # classifier
    with (art_dir / "classifier.pkl").open("rb") as f:
        clf = pickle.load(f)

    return label2id, id2label, clip_name, pretrained, clf


def _proba_to_labels(
    proba_row: np.ndarray,  # shape (num_classes,)
    clf_classes: np.ndarray,
    id2label: Dict[int, str],
) -> Tuple[str, float, str, float]:
    """
    把一行機率轉成 top1/top2（標籤與機率）
    """
    # 排序索引（由大到小）
    order = np.argsort(-proba_row)
    top1_idx = order[0]
    top2_idx = order[1] if len(order) > 1 else top1_idx
    top1_id = int(clf_classes[top1_idx])
    top2_id = int(clf_classes[top2_idx])
    top1_label = id2label.get(top1_id, str(top1_id))
    top2_label = id2label.get(top2_id, str(top2_id))
    return top1_label, float(proba_row[top1_idx]), top2_label, float(proba_row[top2_idx])


# ---------------- 主流程 ----------------
def main():
    args = parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"root not found: {root}")
    art_dir = Path(args.artifacts)
    if not art_dir.exists():
        raise FileNotFoundError(f"artifacts not found: {art_dir}")

    # 載入 artifacts
    label2id, id2label, clip_name, pretrained, clf = _load_artifacts(art_dir)
    print(f"[INFO] Artifacts loaded. CLIP={clip_name}::{pretrained}; classes={len(label2id)}")

    # 準備 OpenCLIP
    model, preprocess = load_openclip(model_name=clip_name, pretrained=pretrained, device=args.device)
    print(f"[INFO] OpenCLIP ready on {args.device}")

    # 確保六個子資料夾存在
    ensure_standard_subdirs(root, labels=list(label2id.keys()))

    # 掃描檔案（預設不遞迴，只看最上層）
    image_exts = set(x.strip().lower() for x in args.image_exts.split(",") if x.strip())
    video_exts = set(x.strip().lower() for x in args.video_exts.split(",") if x.strip())
    files = list_media_files(root, image_exts=image_exts, video_exts=video_exts, recursive=args.recursive)

    # 避免把已經在子資料夾的檔案再處理（若開啟了 recursive）
    if args.recursive:
        label_dirs = { (root / k).resolve() for k in label2id.keys() }
        files = [p for p in files if p.parent.resolve() == root.resolve()]

    total = len(files)
    print(f"[INFO] Found {total} files at top-level of {root}")

    # 結果累積
    rows_csv: List[List] = []
    log_path = str(root / "errors.log")

    # 將所有影像（含影片幀）以批次送進 CLIP；需維持映射以還原到原檔
    pending_images: List[Image.Image] = []
    pending_meta: List[Tuple[str, str, int]] = []  # (media_type, src_path, frame_idx or -1)

    # 影片：收集每支影片的各幀機率，最後聚合
    video_probs: Dict[str, List[np.ndarray]] = defaultdict(list)

    def flush_batch():
        if not pending_images:
            return
        emb = embed_pil_images_in_batches(
            images=pending_images,
            model=model,
            preprocess=preprocess,
            device=args.device,
            batch_size=args.batch_size,
            normalize=True,
        )
        proba = clf.predict_proba(emb)  # shape (N, C)
        for i in range(proba.shape[0]):
            media_type, src_path, frame_idx = pending_meta[i]
            if media_type == "image":
                # 直接決策
                top1, p1, top2, p2 = _proba_to_labels(proba[i], clf.classes_, id2label)
                dst_dir = (root / top1)
                moved_to = ""
                if not args.dry_run:
                    try:
                        final_p = safe_move(src_path, dst_dir, overwrite=args.overwrite)
                        moved_to = str(final_p)
                    except Exception as e:
                        log_error(f"[move] {src_path} → {dst_dir} 失敗 - {e}", log_path)
                rows_csv.append([src_path, "image", top1, f"{p1:.6f}", top2, f"{p2:.6f}", moved_to, ""])
            else:
                # 影片：先暫存機率，稍後聚合
                video_probs[src_path].append(proba[i])

        # 清空暫存
        pending_images.clear()
        pending_meta.clear()

    # 逐檔處理：把圖片與影片幀送入 pending 批次
    for idx, p in enumerate(files, start=1):
        try:
            if is_image(p, image_exts=image_exts):
                try:
                    img = load_image_rgb(p)
                    pending_images.append(img)
                    pending_meta.append(("image", str(p), -1))
                except (FileNotFoundError, UnidentifiedImageError) as e:
                    log_error(f"[image] 無法讀圖：{p} - {e}", log_path)
                    rows_csv.append([str(p), "image", "", "", "", "", "", f"read_error:{e}"])
            elif is_video(p, video_exts=video_exts):
                frames = extract_keyframes_mp4(p, k=max(1, args.keyframes), log_fn=lambda m: log_error(m, log_path))
                if not frames:
                    log_error(f"[video] 無法抽幀：{p}", log_path)
                    rows_csv.append([str(p), "video", "", "", "", "", "", "no_keyframe"])
                    continue
                for fi, frame_img in enumerate(frames):
                    pending_images.append(frame_img)
                    pending_meta.append(("video", str(p), fi))
            else:
                # 非白名單：忽略
                continue

            # 夠一批了就 flush
            if len(pending_images) >= args.batch_size:
                flush_batch()

        except Exception as e:
            log_error(f"[scan] 例外：{p} - {e}", log_path)
            rows_csv.append([str(p), "unknown", "", "", "", "", "", f"exception:{e}"])

    # 清空剩餘批次
    flush_batch()

    # 對影片做聚合（多數決；若平手則取平均機率 argmax）
    for vpath, prob_list in video_probs.items():
        try:
            probs = np.stack(prob_list, axis=0)  # (K, C)
            # 多數決：先取每幀 argmax，再投票
            per_frame_idx = np.argmax(probs, axis=1)
            votes = Counter(int(c) for c in per_frame_idx)
            if len(votes) == 0:
                # 退化：直接平均
                mean_probs = probs.mean(axis=0)
                top1, p1, top2, p2 = _proba_to_labels(mean_probs, clf.classes_, id2label)
            else:
                winner_id = votes.most_common(1)[0][0]  # 這是 class id（依 clf.classes_ 的索引）
                # 找到對應的列位置
                # 注意：per_frame_idx 給的是 column index（不是 class id）→ 把它對應回 class id
                # 上面 winner_id 是 column index；轉成 class id：
                winner_class_id = int(clf.classes_[winner_id])
                top1 = id2label.get(winner_class_id, str(winner_class_id))
                # 取平均機率作為分數顯示
                mean_probs = probs.mean(axis=0)
                top1_alt, p1, top2, p2 = _proba_to_labels(mean_probs, clf.classes_, id2label)
                # 若平均的 top1 跟投票 top1 不同，仍以投票為主，但 p1 用平均的
                if top1 != top1_alt:
                    # 用平均的 top1 機率作為顯示；top2 也沿用平均的
                    pass

            dst_dir = (root / top1)
            moved_to = ""
            if not args.dry_run:
                try:
                    final_p = safe_move(vpath, dst_dir, overwrite=args.overwrite)
                    moved_to = str(final_p)
                except Exception as e:
                    log_error(f"[move-video] {vpath} → {dst_dir} 失敗 - {e}", log_path)
            rows_csv.append([vpath, "video", top1, f"{p1:.6f}", top2, f"{p2:.6f}", moved_to, ""])
        except Exception as e:
            log_error(f"[video-aggregate] 例外：{vpath} - {e}", log_path)
            rows_csv.append([vpath, "video", "", "", "", "", "", f"aggregate_error:{e}"])

    # 輸出 CSV
    csv_out = Path(args.csv_out)
    ensure_dir(csv_out.parent)
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "media_type", "pred_label", "p_max", "top2_label", "p_top2", "moved_to", "error"])
        for r in rows_csv:
            w.writerow(r)

    print(f"[DONE] Processed={len(rows_csv)}  CSV={csv_out.resolve()}")
    if args.dry_run:
        print("[NOTE] dry-run 模式：未移動任何檔案。")
    else:
        print(f"[MOVE] 已將檔案移動到 {root} 底下的各類別子資料夾（overwrite={'ON' if args.overwrite else 'OFF'}）。")


if __name__ == "__main__":
    main()
