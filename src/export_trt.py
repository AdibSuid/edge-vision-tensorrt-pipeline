"""Export YOLO weights to ONNX and build FP32 / FP16 / INT8 TensorRT engines on-device.

Engines are tied to the exact GPU + TensorRT version they were built with, so
they must be built on the Jetson itself and are never committed (see .gitignore).

Pipeline
--------
1. ``.pt -> .onnx`` with Ultralytics (static shape, onnxslim-simplified). The ONNX
   file carries Ultralytics metadata (class names, stride, imgsz) as properties.
2. ``.onnx -> .engine`` with the TensorRT Python API directly (not Ultralytics'
   exporter) for control over:
     * INT8 **with FP16 fallback** (Ultralytics enables INT8 alone, so
       non-quantised layers fall back to FP32, which is slower on Orin).
     * Calibration algorithm (MinMax default; see note below) and a reusable
       calibration cache.
     * A persistent timing cache, which makes rebuilds several times faster.
3. The serialized engine is prefixed with Ultralytics' metadata header
   (``int32 length + JSON``) so ``YOLO("models/yolo11s_int8.engine")`` works
   directly; :func:`strip_metadata` writes a raw plan for ``trtexec``.

Calibration note: YOLO's single ``output0`` tensor concatenates box coordinates
(0-640 px) with class scores (0-1). Entropy calibration clips the long tail of
that distribution and can corrupt box coordinates; MinMax preserves the range.

Usage::

    python3 -m src.export_trt --model models/yolo11s.pt --precision fp32 fp16 int8
    python3 -m src.export_trt --precision int8 --batch-size 4      # batched 4-stream engine
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterator, Optional, Sequence

# Never let Ultralytics pip-install packages over JetPack's CUDA-enabled stack
# (its ONNX simplify step "requires" onnxruntime-gpu, which has no Jetson wheel on PyPI).
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

LOG = logging.getLogger("export_trt")
ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = ("fp32", "fp16", "int8")
CALIB_ALGOS = ("minmax", "entropy")


# --------------------------------------------------------------------------- #
# Naming helpers
# --------------------------------------------------------------------------- #
def onnx_path_for(weights: Path, batch: int) -> Path:
    suffix = "" if batch == 1 else f"_b{batch}"
    return weights.with_name(f"{weights.stem}{suffix}.onnx")


def engine_path_for(weights: Path, precision: str, batch: int, tag: str = "") -> Path:
    suffix = ("" if batch == 1 else f"_b{batch}") + (f"_{tag}" if tag else "")
    return weights.with_name(f"{weights.stem}_{precision}{suffix}.engine")


# --------------------------------------------------------------------------- #
# Step 1: ONNX
# --------------------------------------------------------------------------- #
def export_onnx(weights: Path, imgsz: int, batch: int, force: bool = False) -> Path:
    """Export ``weights`` to a static-shape ONNX file next to it."""
    dst = onnx_path_for(weights, batch)
    if dst.exists() and not force:
        LOG.info("ONNX exists, reusing: %s", dst)
        return dst

    from ultralytics import YOLO

    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found (download yolo11s.pt into models/)")
    # Ultralytics always writes <stem>.onnx next to the weights; export from a
    # temp copy so batch variants never overwrite each other.
    with tempfile.TemporaryDirectory(dir=weights.parent, prefix=".onnx_") as tmp:
        tmp_w = Path(tmp) / weights.name
        shutil.copy2(weights, tmp_w)
        t0 = time.perf_counter()
        out = YOLO(str(tmp_w)).export(
            format="onnx", imgsz=imgsz, batch=batch, dynamic=False,
            simplify=True, half=False, device=0, verbose=False,
        )
        shutil.move(str(out), dst)
    LOG.info("ONNX exported in %.1fs -> %s (%.1f MB)", time.perf_counter() - t0, dst, dst.stat().st_size / 2**20)
    return dst


def onnx_metadata(onnx_file: Path) -> dict[str, str]:
    import onnx

    model = onnx.load(str(onnx_file), load_external_data=False)
    return {p.key: p.value for p in model.metadata_props}


# --------------------------------------------------------------------------- #
# INT8 calibration
# --------------------------------------------------------------------------- #
def letterbox(img: np.ndarray, size: int, pad_value: int = 114) -> np.ndarray:
    """Ultralytics-equivalent LetterBox(auto=False, center=True, scaleup=True)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value,) * 3)


def calib_batches(images: Sequence[Path], batch: int, imgsz: int) -> Iterator[np.ndarray]:
    """Yield float32 NCHW RGB [0,1] batches (incomplete trailing batch dropped)."""
    for i in range(0, len(images) - batch + 1, batch):
        arr = np.empty((batch, 3, imgsz, imgsz), dtype=np.float32)
        for j, p in enumerate(images[i:i + batch]):
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"unreadable calibration image: {p}")
            arr[j] = letterbox(img, imgsz)[:, :, ::-1].transpose(2, 0, 1) / 255.0
        yield arr


def make_calibrator(trt, algo: str, images: Sequence[Path], batch: int, imgsz: int, cache: Path):
    """Build a TensorRT INT8 calibrator; device buffers are torch CUDA tensors (no pycuda)."""
    import torch

    base = trt.IInt8MinMaxCalibrator if algo == "minmax" else trt.IInt8EntropyCalibrator2

    class Calibrator(base):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            base.__init__(self)
            self._iter = calib_batches(images, batch, imgsz)
            self._device = torch.empty((batch, 3, imgsz, imgsz), dtype=torch.float32, device="cuda")
            self._n = 0
            self._total = len(images) // batch

        def get_batch_size(self) -> int:
            return batch

        def get_batch(self, names):  # noqa: ANN001 - TensorRT signature
            try:
                host = next(self._iter)
            except StopIteration:
                return None
            self._device.copy_(torch.from_numpy(host))
            torch.cuda.synchronize()
            self._n += 1
            if self._n % 25 == 0 or self._n == self._total:
                LOG.info("  calibration batch %d/%d", self._n, self._total)
            return [int(self._device.data_ptr())]

        def read_calibration_cache(self):
            if cache.exists():
                LOG.info("  using calibration cache %s", cache)
                return cache.read_bytes()
            return None

        def write_calibration_cache(self, data) -> None:
            cache.write_bytes(bytes(data))
            LOG.info("  wrote calibration cache %s", cache)

    return Calibrator()


# --------------------------------------------------------------------------- #
# Step 2: TensorRT engine
# --------------------------------------------------------------------------- #
def build_engine(
    onnx_file: Path,
    engine_file: Path,
    precision: str,
    *,
    imgsz: int,
    workspace_gb: float = 2.0,
    calib_images: Optional[Sequence[Path]] = None,
    calib_algo: str = "minmax",
    timing_cache: Optional[Path] = None,
) -> Path:
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(0)  # TRT 10: explicit batch is the only mode
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse_from_file(str(onnx_file)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"failed to parse {onnx_file}:\n{errs}")

    inp = network.get_input(0)
    batch = int(inp.shape[0])
    if batch < 1:
        raise RuntimeError(f"expected a static-batch ONNX, got input shape {tuple(inp.shape)}")
    LOG.info("network input %s%s -> output %s%s",
             inp.name, tuple(inp.shape), network.get_output(0).name, tuple(network.get_output(0).shape))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # layer info for trtexec --dumpLayerInfo

    cache_obj = None
    if timing_cache is not None:
        cache_obj = config.create_timing_cache(timing_cache.read_bytes() if timing_cache.exists() else b"")
        config.set_timing_cache(cache_obj, ignore_mismatch=False)

    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if not builder.platform_has_fast_int8:
            raise RuntimeError("this GPU has no fast INT8 support")
        if not calib_images:
            raise RuntimeError("INT8 needs calibration images (run scripts/extract_calib_frames.py)")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)  # FP16 (not FP32) fallback for non-quantised layers
        calib_cache = engine_file.with_suffix(f".{calib_algo}.cache")
        LOG.info("INT8 calibration: %d images, batch %d, %s", len(calib_images), batch, calib_algo)
        config.int8_calibrator = make_calibrator(trt, calib_algo, calib_images, batch, imgsz, calib_cache)

    LOG.info("building %s engine (this takes minutes on Orin Nano)...", precision.upper())
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {precision} engine")
    build_s = time.perf_counter() - t0

    if timing_cache is not None and cache_obj is not None:
        timing_cache.write_bytes(bytes(config.get_timing_cache().serialize()))

    meta = onnx_metadata(onnx_file)
    meta.update({
        "batch": str(batch),
        "precision": precision,
        "calibration": calib_algo if precision == "int8" else None,
        "tensorrt": trt.__version__,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    meta = {k: v for k, v in meta.items() if v is not None}
    header = json.dumps(meta).encode()
    tmp = engine_file.with_suffix(".engine.part")
    with open(tmp, "wb") as fh:  # Ultralytics engine format: int32 len + JSON + plan
        fh.write(len(header).to_bytes(4, byteorder="little", signed=True))
        fh.write(header)
        fh.write(bytes(serialized))
    tmp.replace(engine_file)  # atomic: never leave a half-written engine behind
    LOG.info("built %s in %.0fs -> %s (%.1f MB)", precision.upper(), build_s, engine_file,
             engine_file.stat().st_size / 2**20)
    return engine_file


def strip_metadata(engine_file: Path, out: Path) -> Path:
    """Write the raw TensorRT plan (no Ultralytics header) for trtexec --loadEngine."""
    data = engine_file.read_bytes()
    n = int.from_bytes(data[:4], byteorder="little", signed=True)
    start = 4 + n if 0 < n < 1 << 20 and data[4:5] == b"{" else 0
    out.write_bytes(data[start:])
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="YOLO -> ONNX -> TensorRT (FP32/FP16/INT8) on Jetson")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "yolo11s.pt")
    ap.add_argument("--precision", nargs="+", choices=PRECISIONS, default=list(PRECISIONS))
    ap.add_argument("--batch-size", type=int, default=1, help="static engine batch (e.g. 4 = one frame per stream)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib-dir", type=Path, default=ROOT / "data" / "calib" / "images")
    ap.add_argument("--calib-algo", choices=CALIB_ALGOS, default="minmax")
    ap.add_argument("--max-calib", type=int, default=300, help="cap on calibration images used")
    ap.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace (GiB)")
    ap.add_argument("--timing-cache", type=Path, default=ROOT / "models" / "timing.cache")
    ap.add_argument("--tag", default="", help="suffix for engine names, e.g. 'entropy' for experiments")
    ap.add_argument("--force", action="store_true", help="rebuild ONNX/engines even if present")
    ap.add_argument("--onnx-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")

    if args.batch_size < 1 or args.imgsz % 32:
        ap.error("--batch-size must be >= 1 and --imgsz a multiple of 32")

    onnx_file = export_onnx(args.model, args.imgsz, args.batch_size, force=args.force)
    if args.onnx_only:
        return 0

    calib_images: list[Path] = []
    if "int8" in args.precision:
        calib_images = sorted(args.calib_dir.glob("*.jpg"))[: args.max_calib]
        if len(calib_images) < args.batch_size:
            LOG.error("need >= %d calibration images in %s (run scripts/extract_calib_frames.py)",
                      args.batch_size, args.calib_dir)
            return 1
        if len(calib_images) < 200:
            LOG.warning("only %d calibration images; 200-300 recommended", len(calib_images))

    for precision in args.precision:
        engine = engine_path_for(args.model, precision, args.batch_size, args.tag)
        if engine.exists() and not args.force:
            LOG.info("engine exists, skipping (use --force): %s", engine)
            continue
        build_engine(
            onnx_file, engine, precision,
            imgsz=args.imgsz, workspace_gb=args.workspace,
            calib_images=calib_images, calib_algo=args.calib_algo,
            timing_cache=args.timing_cache,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
