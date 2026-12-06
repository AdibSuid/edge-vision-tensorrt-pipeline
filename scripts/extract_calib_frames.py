#!/usr/bin/env python3
"""Extract evenly spaced INT8 calibration frames from the clips in videos/.

Frames are sampled uniformly over each video's full duration (equal share per
video) and resized to the pipeline's ingest resolution (default 1280x720, the
``output_size`` the GStreamer readers deliver), so calibration statistics match
what the engine sees in production. Output:

    data/calib/images/<video>_<frame>.jpg
    data/calib/calib.yaml        # Ultralytics-style dataset YAML (train/val -> images)

Usage:
    python3 scripts/extract_calib_frames.py --num-frames 300
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

LOG = logging.getLogger("extract_calib")
ROOT = Path(__file__).resolve().parents[1]

# COCO-80 names (YOLO11 pretrained); kept here so calib.yaml is self-contained.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def split_counts(total: int, n_videos: int) -> list[int]:
    base, extra = divmod(total, n_videos)
    return [base + (1 if i < extra else 0) for i in range(n_videos)]


def extract(video: Path, count: int, out_dir: Path, size: tuple[int, int] | None, quality: int) -> int:
    cap = cv2.VideoCapture(str(video))  # offline CPU decode is fine for a one-off job
    if not cap.isOpened():
        LOG.error("cannot open %s", video)
        return 0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        LOG.error("%s reports no frames", video)
        return 0
    # Centre of `count` equal-width bins -> uniform coverage, avoids the very first/last frame.
    targets = sorted({int((i + 0.5) * n_frames / count) for i in range(count)})
    wanted, saved, idx = set(targets), 0, 0
    while saved < len(targets):
        ok = cap.grab()  # sequential grab is far faster than seeking for each frame
        if not ok:
            break
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok:
                if size and (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                path = out_dir / f"{video.stem}_{idx:05d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                saved += 1
        idx += 1
    cap.release()
    LOG.info("%-20s %4d/%d frames (of %d total)", video.name, saved, len(targets), n_frames)
    return saved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "videos")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "calib")
    ap.add_argument("--num-frames", type=int, default=300, help="total frames across all videos")
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"),
                    help="resize to ingest resolution; pass 0 0 to keep native")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    videos = sorted(p for p in args.videos.glob("*.mp4") if not p.name.startswith("."))
    if not videos:
        LOG.error("no .mp4 files in %s (run scripts/download_samples.sh)", args.videos)
        return 1
    if not 1 <= args.num_frames <= 5000:
        LOG.error("--num-frames must be in [1, 5000]")
        return 1

    img_dir = args.out / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)  # deterministic set: never mix old and new frames
    img_dir.mkdir(parents=True)
    size = tuple(args.size) if all(args.size) else None

    total = sum(
        extract(v, c, img_dir, size, args.quality)
        for v, c in zip(videos, split_counts(args.num_frames, len(videos)))
    )
    if total == 0:
        LOG.error("no frames extracted")
        return 1

    calib_yaml = args.out / "calib.yaml"
    calib_yaml.write_text(yaml.safe_dump({
        "path": str(args.out.resolve()),
        "train": "images",
        "val": "images",
        "names": dict(enumerate(COCO_NAMES)),
    }, sort_keys=False))

    sample = cv2.imread(str(next(img_dir.glob("*.jpg"))))
    LOG.info("wrote %d frames (%dx%d) to %s; dataset yaml: %s",
             total, sample.shape[1], sample.shape[0], img_dir, calib_yaml)
    mean = np.mean([cv2.imread(str(p)).mean() for p in sorted(img_dir.glob("*.jpg"))[::10]])
    LOG.info("mean pixel intensity (sampled): %.1f", mean)
    return 0


if __name__ == "__main__":
    sys.exit(main())
