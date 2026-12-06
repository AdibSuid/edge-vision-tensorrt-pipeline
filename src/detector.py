"""GPU-resident YOLO detector: letterbox, inference and NMS without leaving the GPU.

Why not ``YOLO.predict``? Profiling the batch-4 INT8 engine on Orin Nano
(MAXN_SUPER) showed each 4-frame call spending **9.1 ms** in CPU letterboxing and
**8.7 ms** in NMS / ``Results`` construction around a **13.5 ms** TensorRT
inference - more than half the frame budget for 4 x 30 FPS. This module keeps
everything on the GPU:

1. uint8 HWC frames -> CUDA once, BGR->RGB + bilinear resize + 114-grey pad
   (same geometry as Ultralytics ``LetterBox(auto=False, center=True)``),
2. Ultralytics ``AutoBackend`` forward (TensorRT engine or PyTorch ``.pt``),
3. vectorised NMS: slice only the wanted class rows, max-score, confidence
   filter for the whole batch at once, then ``torchvision.ops.batched_nms``
   (class-aware, same IoU default 0.7 as ``predict``). Ultralytics' generic NMS
   scores all 80 classes per image in a Python loop: 9.3 ms -> ~1.5 ms here,
4. boxes mapped back to original pixel coordinates, returned as NumPy arrays.

Output is directly consumable by ``supervision.Detections``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PAD_VALUE = 114 / 255.0


@dataclass
class FrameDetections:
    xyxy: np.ndarray  # (N, 4) float32, original-frame pixels
    confidence: np.ndarray  # (N,) float32
    class_id: np.ndarray  # (N,) int64
    frame_size: tuple[int, int]  # (w, h)


@dataclass
class DetectTimings:
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


def static_batch(model_path: Path) -> int:
    """Static batch from an engine's Ultralytics metadata header; 0 for PyTorch / dynamic."""
    if model_path.suffix != ".engine":
        return 0
    with open(model_path, "rb") as fh:
        n = int.from_bytes(fh.read(4), byteorder="little", signed=True)
        try:
            return int(json.loads(fh.read(n).decode()).get("batch", 1))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return 1


class GpuYoloDetector:
    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        classes: Optional[Sequence[int]] = None,
        max_det: int = 300,
        device: str = "cuda:0",
    ) -> None:
        from torchvision.ops import batched_nms
        from ultralytics.nn.autobackend import AutoBackend

        self.path = Path(model_path)
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self.device = torch.device(device)
        self.backend = AutoBackend(str(self.path), device=self.device, fp16=False, verbose=False)
        self.names: dict[int, str] = self.backend.names
        self.batch = static_batch(self.path)  # 0 = any batch size
        self.classes = list(classes) if classes is not None else None
        self._class_idx = (torch.tensor(self.classes, device=self.device) if self.classes is not None
                           else torch.arange(len(self.names), device=self.device))
        self._batched_nms = batched_nms
        # Reusable input buffer (static engines always see the same shape).
        self._buf: Optional[torch.Tensor] = None
        self.backend.warmup(imgsz=(self.batch or 1, 3, imgsz, imgsz))

    def set_classes(self, names: Optional[Sequence[str]]) -> None:
        """Restrict detection to these class names (None/empty = all classes)."""
        self.classes = self.class_ids(names) if names else None
        self._class_idx = (torch.tensor(self.classes, device=self.device) if self.classes is not None
                           else torch.arange(len(self.names), device=self.device))

    def class_ids(self, names: Sequence[str]) -> list[int]:
        lookup = {v: k for k, v in self.names.items()}
        missing = [n for n in names if n not in lookup]
        if missing:
            raise ValueError(f"unknown classes {missing}; model has {list(self.names.values())[:10]}...")
        return [lookup[n] for n in names]

    def _input(self, b: int) -> torch.Tensor:
        if self._buf is None or self._buf.shape[0] != b:
            self._buf = torch.empty((b, 3, self.imgsz, self.imgsz), dtype=torch.float32, device=self.device)
        return self._buf

    @torch.inference_mode()
    def __call__(self, frames: Sequence[np.ndarray]) -> tuple[list[FrameDetections], DetectTimings]:
        n = len(frames)
        if n == 0:
            return [], DetectTimings()
        b = self.batch or n
        if n > b:
            raise ValueError(f"{n} frames for a static batch-{b} engine")
        s = self.imgsz
        t0 = time.perf_counter()

        x = self._input(b)
        x.fill_(PAD_VALUE)  # also blanks padding slots of a static batch
        geometry = []
        for i, f in enumerate(frames):
            h, w = f.shape[:2]
            r = min(s / h, s / w)
            nh, nw = int(round(h * r)), int(round(w * r))
            top, left = int(round((s - nh) / 2 - 0.1)), int(round((s - nw) / 2 - 0.1))
            img = torch.from_numpy(f).to(self.device, non_blocking=True)  # HWC uint8 BGR
            img = img.permute(2, 0, 1).flip(0).unsqueeze(0).float()  # 1x3xHxW RGB
            if (nh, nw) != (h, w):
                img = F.interpolate(img, size=(nh, nw), mode="bilinear", align_corners=False)
            x[i, :, top:top + nh, left:left + nw] = img[0].div_(255.0)
            geometry.append((r, left, top, w, h))
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()

        y = self.backend(x)
        if isinstance(y, (list, tuple)):
            y = y[0]
        torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()

        # y: (B, 4 + nc, anchors) -> boxes (cx, cy, w, h) and per-class scores
        y = y[:n]
        scores = y[:, 4:, :].index_select(1, self._class_idx)  # (n, k, A): only wanted classes
        conf, j = scores.max(1)  # (n, A)
        img_i, anc_i = (conf > self.conf).nonzero(as_tuple=True)
        xywh = y[img_i, :4, anc_i]  # (M, 4)
        xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        c, cls = conf[img_i, anc_i], self._class_idx[j[img_i, anc_i]]
        # class- AND image-aware NMS in one call (group id = image * nc + class)
        keep = self._batched_nms(xyxy, c, img_i * len(self.names) + cls, self.iou)
        rows = torch.cat([xyxy[keep], c[keep, None], cls[keep, None].float(), img_i[keep, None].float()], 1)
        rows = rows.cpu().numpy()  # single device->host transfer for the whole batch
        out: list[FrameDetections] = []
        for i, (r, left, top, w, h) in enumerate(geometry):
            p = rows[rows[:, 6] == i][: self.max_det]  # keep is score-sorted
            boxes = p[:, :4].copy()
            boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / r, 0, w)
            boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / r, 0, h)
            out.append(FrameDetections(
                xyxy=boxes.astype(np.float32),
                confidence=p[:, 4].astype(np.float32),
                class_id=p[:, 5].astype(np.int64),
                frame_size=(w, h),
            ))
        t3 = time.perf_counter()
        return out, DetectTimings((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
