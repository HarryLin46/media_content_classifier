# utils_media.py
# -*- coding: utf-8 -*-
"""
通用媒體工具（訓練與推論共用；CPU 友善）
- 列舉檔案（影像/影片）
- 影像載入（Pillow）
- 影片抽幀（OpenCV；均勻取樣或中間幀）
- OpenCLIP 載入與前處理（CPU）
- 批次嵌入（可正規化）
- 安全移動（允許覆蓋、不改名；跨磁碟 fallback）
- CSV/日誌 輔助

依賴：torch, open_clip_torch, pillow, opencv-python, numpy
"""

from __future__ import annotations

import os
import csv
import shutil
import datetime as _dt
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# OpenCV 主要用於 mp4 抽幀
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

# OpenCLIP / Torch
import torch
import torch.nn.functional as F
import open_clip


# --------- 常數：副檔名白名單 ---------
DEFAULT_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
DEFAULT_VIDEO_EXTS = {".mp4"}


# --------- 檔案/路徑工具 ---------
def ensure_dir(p: Path | str) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_media_files(
    root: Path | str,
    image_exts: Optional[Iterable[str]] = None,
    video_exts: Optional[Iterable[str]] = None,
    recursive: bool = False,
) -> List[Path]:
    """
    列舉 root 底下的影像/影片檔路徑（預設不遞迴）。
    """
    root = Path(root)
    image_exts = set((image_exts or DEFAULT_IMAGE_EXTS))
    video_exts = set((video_exts or DEFAULT_VIDEO_EXTS))
    exts = image_exts | video_exts

    files: List[Path] = []
    if recursive:
        it = root.rglob("*")
    else:
        it = root.iterdir()
    for p in it:
        if p.is_file():
            if p.suffix.lower() in exts:
                files.append(p)
    # 避免順序不穩定：以檔名排序
    files.sort(key=lambda x: x.name.lower())
    return files


def is_image(path: Path | str, image_exts: Optional[Iterable[str]] = None) -> bool:
    image_exts = set((image_exts or DEFAULT_IMAGE_EXTS))
    return Path(path).suffix.lower() in image_exts


def is_video(path: Path | str, video_exts: Optional[Iterable[str]] = None) -> bool:
    video_exts = set((video_exts or DEFAULT_VIDEO_EXTS))
    return Path(path).suffix.lower() in video_exts


# --------- 影像/影片載入與抽幀 ---------
def load_image_rgb(path: Path | str) -> Image.Image:
    """
    用 Pillow 載入並轉成 RGB（GIF 取首幀在外部按需處理）。
    """
    img = Image.open(path)
    try:
        # 若是 GIF，可以先讓呼叫端自行決定是否只取首幀
        if img.mode != "RGB":
            img = img.convert("RGB")
    except Exception:
        # 有些損壞檔可能在 convert 才爆；讓上層處理
        raise
    return img


def _video_frame_count(cap) -> int:
    # OpenCV 取得總幀數（不同編碼器有時不精準，但夠用）
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return max(cnt, 0)


def _frame_indices_evenly(frame_count: int, k: int) -> List[int]:
    """
    在 [0, frame_count-1] 均勻取 k 個索引；k<=0 則回傳空列表。
    """
    if frame_count <= 0 or k <= 0:
        return []
    if k == 1:
        return [max(frame_count // 2, 0)]
    # 均勻取樣，避免兩端越界
    xs = np.linspace(0, max(frame_count - 1, 0), num=k, dtype=int)
    # 去重避免重複索引
    uniq = sorted(set(int(i) for i in xs))
    return uniq


def extract_keyframes_mp4(
    video_path: Path | str,
    k: int = 1,
    resize_long_side: Optional[int] = None,
    log_fn=None,
) -> List[Image.Image]:
    """
    從 mp4 抽取 k 個關鍵幀（均勻取樣），回傳 PIL.Image 列表（RGB）。
    若 OpenCV 不可用或讀取失敗，回傳空列表。
    """
    if not _HAS_CV2:
        if log_fn:
            log_fn(f"[extract_keyframes_mp4] OpenCV 未安裝，無法處理影片：{video_path}")
        return []

    p = str(video_path)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        if log_fn:
            log_fn(f"[extract_keyframes_mp4] 無法開啟影片：{video_path}")
        return []

    frame_count = _video_frame_count(cap)
    idxs = _frame_indices_evenly(frame_count, k)

    frames: List[Image.Image] = []
    for idx in idxs:
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # BGR → RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if resize_long_side is not None and resize_long_side > 0:
                h, w = rgb.shape[:2]
                scale = resize_long_side / max(h, w)
                if scale < 1.0:
                    new_w = max(1, int(w * scale))
                    new_h = max(1, int(h * scale))
                    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(rgb)
            frames.append(img)
        except Exception as e:
            if log_fn:
                log_fn(f"[extract_keyframes_mp4] 讀取幀失敗 idx={idx}：{video_path} - {e}")
            continue
    cap.release()
    return frames


def extract_mid_frame_mp4(video_path: Path | str, **kwargs) -> Optional[Image.Image]:
    """
    取中間幀（k=1 的特例）。
    """
    frames = extract_keyframes_mp4(video_path, k=1, **kwargs)
    return frames[0] if frames else None


# --------- OpenCLIP 模型與嵌入 ---------
def load_openclip(
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    device: str = "cpu",
):
    """
    載入 OpenCLIP 模型與推論前處理（val preprocess）。
    回傳: (model, preprocess)
    """
    device = torch.device(device)
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    model.eval()
    return model, preprocess


@torch.no_grad()
def embed_pil_images_in_batches(
    images: Sequence[Image.Image],
    model,
    preprocess,
    device: str = "cpu",
    batch_size: int = 64,
    normalize: bool = True,
) -> np.ndarray:
    """
    將一批 PIL.Image 轉成 OpenCLIP 圖像嵌入 (N, D)；支援 CPU。
    """
    device = torch.device(device)
    feats: List[np.ndarray] = []

    batch: List[torch.Tensor] = []
    for img in images:
        x = preprocess(img)  # (3,H,W), 已是張量
        batch.append(x)
        if len(batch) >= batch_size:
            feats.append(_encode_batch(batch, model, device, normalize))
            batch.clear()

    if batch:
        feats.append(_encode_batch(batch, model, device, normalize))

    arr = np.concatenate(feats, axis=0) if feats else np.zeros((0, model.visual.output_dim), dtype=np.float32)
    return arr


def _encode_batch(
    batch_tensors: List[torch.Tensor],
    model,
    device: torch.device,
    normalize: bool,
) -> np.ndarray:
    xb = torch.stack(batch_tensors, dim=0).to(device)
    feats = model.encode_image(xb)
    if normalize:
        feats = F.normalize(feats, dim=-1)
    return feats.cpu().numpy().astype(np.float32)


# --------- CSV / 記錄 ---------
def write_csv(rows: Iterable[Sequence], dst_csv: Path | str, header: Optional[Sequence[str]] = None):
    dst_csv = Path(dst_csv)
    ensure_dir(dst_csv.parent)
    with dst_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if header:
            w.writerow(list(header))
        for r in rows:
            w.writerow(list(r))


def log_error(msg: str, log_path: Path | str = "errors.log"):
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        # 不能因為寫 log 失敗而中止
        pass


# --------- 檔案移動（允許覆蓋、不改名） ---------
def safe_move(
    src: Path | str,
    dst_dir: Path | str,
    overwrite: bool = True,
) -> Path:
    """
    將檔案移到 dst_dir（允許覆蓋、不改名）；跨磁碟時 fallback 為 copy2+刪除。
    回傳最終目的地完整路徑。
    """
    src_p = Path(src)
    dst_dir_p = ensure_dir(dst_dir)
    dst_p = dst_dir_p / src_p.name

    if overwrite and dst_p.exists():
        try:
            if dst_p.is_file():
                dst_p.unlink()
            else:
                shutil.rmtree(dst_p, ignore_errors=True)
        except Exception as e:
            # 覆蓋前清理失敗，不阻斷，但紀錄
            log_error(f"[safe_move] 覆蓋前清理失敗：{dst_p} - {e}")

    try:
        shutil.move(str(src_p), str(dst_p))
        return dst_p
    except Exception:
        # 跨磁碟或其他狀況：copy2 後刪除
        try:
            shutil.copy2(str(src_p), str(dst_p))
            try:
                src_p.unlink()
            except Exception as e_rm:
                log_error(f"[safe_move] 拷貝後刪除原檔失敗：{src_p} - {e_rm}")
            return dst_p
        except Exception as e2:
            log_error(f"[safe_move] 移動/複製失敗：{src_p} → {dst_p} - {e2}")
            raise


# --------- 輔助：標準六類名稱（供推論時建立子資料夾） ---------
STANDARD_LABELS = ["成員", "battle", "史萊姆", "相機", "純收藏", "其他"]


def ensure_standard_subdirs(root: Path | str, labels: Optional[Sequence[str]] = None) -> List[Path]:
    """
    在 root 底下確保存在六個（或提供的）子資料夾；回傳其路徑列表。
    """
    labels = list(labels or STANDARD_LABELS)
    return [ensure_dir(Path(root) / lb) for lb in labels]
