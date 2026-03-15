# train_clip_linear.py
# -*- coding: utf-8 -*-
"""
CPU 訓練：OpenCLIP 圖像嵌入 + Logistic Regression 分類頭
- 載入 ./data/dataset.csv (path,label) 與 ./artifacts/label2id.json
- 以 utils_media 的 OpenCLIP 前處理與嵌入函式在 CPU 抽特徵
- 使用 sklearn.LogisticRegression 訓練 6 類分類器
- 輸出：
    ./artifacts/
      - classifier.pkl    (sklearn 模型)
      - clip_name.txt     (所用的 OpenCLIP 名稱)
      - label2id.json     (覆寫一份，確保與訓練時一致)
      - report.txt        (訓練摘要與 train 上的簡單指標)
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from utils import (
    ensure_dir,
    load_openclip,
    embed_pil_images_in_batches,
    load_image_rgb,
    log_error,
)

# ---------------- CLI ----------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a CPU logistic regression head on OpenCLIP embeddings.")
    p.add_argument("--dataset_csv", type=str, default="./data/dataset.csv",
                   help="輸入：由 prepare_balanced_dataset.py 產生的 CSV (path,label)")
    p.add_argument("--label2id", type=str, default="./artifacts/label2id.json",
                   help="輸入：label->id 對應表")
    p.add_argument("--clip", type=str, default="ViT-B-32",
                   help="OpenCLIP 模型名稱 (e.g., ViT-B-32, ViT-L-14)")
    p.add_argument("--pretrained", type=str, default="laion2b_s34b_b79k",
                   help="OpenCLIP 預訓練權重代號")
    p.add_argument("--device", type=str, default="cpu", help="裝置，預設 cpu")
    p.add_argument("--batch_size", type=int, default=64, help="OpenCLIP 前向批次大小")
    p.add_argument("--embed_chunk", type=int, default=512,
                   help="一次從磁碟載入多少張影像再送進嵌入函式（避免一次載太多）")
    p.add_argument("--max_iter", type=int, default=1000, help="LogisticRegression 的最大迭代數")
    p.add_argument("--C", type=float, default=1.0, help="LogisticRegression 的正則化係數 (inverse of regularization strength)")
    p.add_argument("--save_dir", type=str, default="./artifacts", help="輸出目錄")
    p.add_argument("--shuffle", action="store_true", help="訓練前是否打散資料（預設不打散）")
    p.add_argument("--seed", type=int, default=42, help="隨機種子（打散時用）")
    return p.parse_args()


# ---------------- 資料讀取 ----------------
def read_dataset_csv(csv_path: Path) -> List[Tuple[Path, str]]:
    rows: List[Tuple[Path, str]] = []
    if not csv_path.exists():
        raise FileNotFoundError(f"dataset_csv not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd, None)
        # 允許有無標頭兩種情況
        if header is not None and header[:2] == ["path", "label"]:
            pass
        else:
            # 沒有標頭：把剛讀的第一行視為資料行
            if header:
                rows.append((Path(header[0]), header[1]))
        for line in rd:
            if not line:
                continue
            rows.append((Path(line[0]), line[1]))
    return rows


# ---------------- 主流程 ----------------
def main():
    args = parse_args()

    dataset_csv = Path(args.dataset_csv)
    label2id_path = Path(args.label2id)
    save_dir = ensure_dir(args.save_dir)

    # 讀 label2id
    if not label2id_path.exists():
        raise FileNotFoundError(f"label2id.json not found: {label2id_path}")
    with label2id_path.open("r", encoding="utf-8") as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}

    # 讀 dataset 列表
    rows = read_dataset_csv(dataset_csv)
    if args.shuffle:
        import random
        rnd = random.Random(args.seed)
        rnd.shuffle(rows)

    # 載入 OpenCLIP 模型（CPU）
    print(f"[INFO] Loading OpenCLIP: {args.clip} / {args.pretrained} on {args.device}")
    model, preprocess = load_openclip(model_name=args.clip, pretrained=args.pretrained, device=args.device)

    # 逐批載圖 → 產生嵌入
    feats_list: List[np.ndarray] = []
    labels_list: List[int] = []

    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i + n]

    total = len(rows)
    ok_count = 0
    skip_count = 0

    print(f"[INFO] Building embeddings on CPU ... total samples: {total}")
    for chunk_idx, batch_rows in enumerate(chunks(rows, args.embed_chunk), start=1):
        pil_images: List[Image.Image] = []
        batch_labels: List[int] = []
        for (p, lb) in batch_rows:
            try:
                img = load_image_rgb(p)
                pil_images.append(img)
                batch_labels.append(int(label2id[lb]))
                ok_count += 1
            except (FileNotFoundError, UnidentifiedImageError) as e:
                log_error(f"[train] 無法讀圖：{p} - {e}")
                skip_count += 1
            except KeyError:
                log_error(f"[train] 未知標籤：{lb}（請檢查 label2id.json）")
                skip_count += 1
            except Exception as e:
                log_error(f"[train] 例外：{p} - {e}")
                skip_count += 1

        if not pil_images:
            continue

        emb = embed_pil_images_in_batches(
            images=pil_images,
            model=model,
            preprocess=preprocess,
            device=args.device,
            batch_size=args.batch_size,
            normalize=True,  # CLIP 內積友善
        )
        feats_list.append(emb)
        labels_list.extend(batch_labels)

        print(f"  - chunk {chunk_idx:03d}: +{len(pil_images)} (accum {sum(x.shape[0] for x in feats_list)}/{total})", flush=True)

    if not feats_list:
        print("[ERROR] 沒有可用的樣本（可能都讀取失敗）。", file=sys.stderr)
        sys.exit(1)

    X = np.concatenate(feats_list, axis=0)
    y = np.array(labels_list, dtype=np.int64)
    print(f"[INFO] Embeddings done → X: {X.shape}, y: {y.shape} (skipped: {skip_count})")

    # 訓練 Logistic Regression（CPU）
    print("[INFO] Training LogisticRegression (multinomial, lbfgs, class_weight=balanced) ...")
    clf = LogisticRegression(
        penalty="l2",
        C=args.C,
        max_iter=args.max_iter,
        solver="lbfgs",
        multi_class="multinomial",
        class_weight="balanced",
        n_jobs=None,  # CPU 單進程即可
        verbose=0,
    )
    clf.fit(X, y)

    # 在訓練集上做簡單評估（最小實作）
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)
    try:
        report = classification_report(y, y_pred, target_names=[id2label[i] for i in sorted(id2label)], digits=4)
    except Exception:
        report = "N/A"

    # 儲存模型與對應資訊
    with open(save_dir / "classifier.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(save_dir / "clip_name.txt", "w", encoding="utf-8") as f:
        f.write(f"{args.clip}::{args.pretrained}\n")
    # 覆寫一份 label2id 到 artifacts（確保同步）
    with open(save_dir / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)

    # 輸出訓練摘要
    report_txt = (save_dir / "report.txt")
    with report_txt.open("w", encoding="utf-8") as f:
        f.write("== Train Summary ==\n")
        f.write(f"Samples (ok/skip): {len(y)}/{skip_count}\n")
        f.write(f"Embedding dim: {X.shape[1]}\n")
        f.write(f"CLIP: {args.clip}::{args.pretrained}\n")
        f.write(f"Train Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print("== Train Summary ==")
    print(f"Samples (ok/skip): {len(y)}/{skip_count}")
    print(f"Embedding dim: {X.shape[1]}")
    print(f"CLIP: {args.clip}::{args.pretrained}")
    print(f"Train Accuracy: {acc:.4f}")
    print(report)
    print(f"[SAVED] classifier.pkl, clip_name.txt, label2id.json, report.txt → {save_dir.resolve()}")


if __name__ == "__main__":
    main()
