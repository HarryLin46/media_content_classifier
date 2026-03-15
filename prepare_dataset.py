# prepare_balanced_dataset.py
# -*- coding: utf-8 -*-
"""
從 6 個已分類資料夾建立「平衡訓練清單」：
- 影像：直接納入
- 影片（.mp4）：抽取中間幀（存到 ./cache/keyframes/<label>/xxx_mid.jpg）後納入
- 每類上限 --per_class_cap（不足則全取）
- 產出：
  - ./data/dataset.csv      (兩欄：path,label)
  - ./artifacts/label2id.json
需要：utils_media.py（同資料夾）
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from utils import (
    DEFAULT_IMAGE_EXTS,
    DEFAULT_VIDEO_EXTS,
    STANDARD_LABELS,
    extract_mid_frame_mp4,
    ensure_dir,
    write_csv,
    log_error,
    is_image,
    is_video,
)

# ---------------- CLI ----------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare a balanced dataset CSV from 6 labeled folders (images + mp4 keyframes)."
    )
    p.add_argument("--root", type=str, required=True,
                   help="父資料夾路徑，底下應有 6 個子資料夾（成員、battle、史萊姆、相機、純收藏、其他）")
    p.add_argument("--per_class_cap", type=int, default=200,
                   help="每類最多取多少筆（不足則全取）")
    p.add_argument("--seed", type=int, default=42, help="抽樣隨機種子（可重現）")
    p.add_argument("--image_exts", type=str, default=",".join(sorted(DEFAULT_IMAGE_EXTS)),
                   help="影像副檔名白名單（逗號分隔）")
    p.add_argument("--video_exts", type=str, default=",".join(sorted(DEFAULT_VIDEO_EXTS)),
                   help="影片副檔名白名單（逗號分隔）")
    p.add_argument("--labels", type=str, default=",".join(STANDARD_LABELS),
                   help="類別名稱清單（逗號分隔；預設為標準六類）")
    p.add_argument("--keyframe_dir", type=str, default="./cache/keyframes",
                   help="影片抽幀輸出目錄（將依 label 建子資料夾）")
    p.add_argument("--out_csv", type=str, default="./data/dataset.csv",
                   help="輸出 CSV 路徑（兩欄：path,label）")
    p.add_argument("--label2id", type=str, default="./artifacts/label2id.json",
                   help="輸出 label->id 對應表路徑")
    p.add_argument("--recursive", action="store_true",
                   help="是否遞迴掃描每個類別子資料夾（預設僅掃描最上層）")
    return p.parse_args()


# ---------------- 主流程 ----------------
def main():
    args = parse_args()
    rng = random.Random(args.seed)

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"root not found: {root}")

    labels: List[str] = [s.strip() for s in args.labels.split(",") if s.strip()]
    image_exts = set(x.strip().lower() for x in args.image_exts.split(",") if x.strip())
    video_exts = set(x.strip().lower() for x in args.video_exts.split(",") if x.strip())

    # 確保 keyframe / data / artifacts 目錄存在
    key_root = ensure_dir(args.keyframe_dir)
    ensure_dir(Path(args.out_csv).parent)
    ensure_dir(Path(args.label2id).parent)

    # 建立 label->id 對應（固定順序）
    label2id: Dict[str, int] = {lb: i for i, lb in enumerate(labels)}

    # 收集候選樣本（影像 & 影片中幀）
    # dict[label] = List[path_str]
    candidates: Dict[str, List[str]] = {lb: [] for lb in labels}

    for lb in labels:
        subdir = root / lb
        if not subdir.exists():
            print(f"[警告] 找不到類別資料夾：{subdir}（略過）")
            continue

        it = subdir.rglob("*") if args.recursive else subdir.iterdir()
        for p in it:
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            try:
                if suf in image_exts:
                    # 影像直接加入
                    candidates[lb].append(str(p.resolve()))
                elif suf in video_exts:
                    # 影片取中間幀 → 存到 keyframes/<label>/xxx_mid.jpg
                    mid_img = extract_mid_frame_mp4(p, log_fn=log_error)
                    if mid_img is None:
                        continue
                    out_dir = ensure_dir(key_root / lb)
                    out_path = out_dir / f"{p.stem}_mid.jpg"
                    # 直接覆蓋即可（代表幀）
                    try:
                        mid_img.save(out_path, format="JPEG", quality=95)
                    except Exception as e:
                        log_error(f"[keyframe_save] 失敗：{out_path} - {e}")
                        continue
                    candidates[lb].append(str(out_path.resolve()))
            except Exception as e:
                log_error(f"[scan] 讀取檔案失敗：{p} - {e}")
                continue

    # 依每類上限抽樣
    selected: List[Tuple[str, str]] = []  # (path, label)
    summary_rows: List[Tuple[str, int, int]] = []  # (label, total_in_pool, taken)

    for lb in labels:
        pool = candidates.get(lb, [])
        total = len(pool)
        if total == 0:
            summary_rows.append((lb, 0, 0))
            continue

        if total <= args.per_class_cap:
            take = pool[:]  # 全取
        else:
            take = rng.sample(pool, args.per_class_cap)

        # 為了訓練程式的隨機性與公平性，整體再隨機打散
        rng.shuffle(take)

        selected.extend((path, lb) for path in take)
        summary_rows.append((lb, total, len(take)))

    # 全部打散後寫 CSV
    rng.shuffle(selected)
    write_csv(selected, args.out_csv, header=("path", "label"))

    # 存 label2id.json
    with open(args.label2id, "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    # 輸出摘要
    print("== Summary ==")
    for lb, total, taken in summary_rows:
        print(f"{lb}: 候選 {total} → 取樣 {taken}（上限 {args.per_class_cap}）")
    print(f"總樣本數：{len(selected)}")
    print(f"CSV：{Path(args.out_csv).resolve()}")
    print(f"label2id.json：{Path(args.label2id).resolve()}")
    print(f"Keyframes 根目錄：{key_root.resolve()}")


if __name__ == "__main__":
    main()
