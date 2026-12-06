"""Standardized throughput / latency / power benchmark for YOLO on Jetson.

Each configuration runs against the live, hardware-decoded RTSP streams from
:mod:`src.gst_reader` (so NVDEC/VIC load and frame copies are included), while
``tegrastats`` and ``psutil`` sample GPU utilisation, board power and memory.

Modes
-----
``saturate`` (default)
    Inference runs flat out on the newest frame of each stream (a frame may be
    re-used). Measures pipeline *capacity*: with 30 FPS cameras a real-time
    1-stream test would cap every precision at 30 FPS and hide the differences.
``live``
    Only frames that arrived since the last inference are processed. Measures
    real end-to-end latency (camera frame arrival -> detections ready).

Latency definitions
-------------------
* ``inference`` - model forward only (Ultralytics' CUDA-synchronised timer;
  for TensorRT this includes input/output copies to/from GPU memory).
* ``frame latency`` - wall time from frame arrival in the appsink to results
  ready (queueing + pre-process + inference + NMS).
* ``GPU compute`` (``--trtexec``) - pure engine execution from ``trtexec``.

Usage::

    python3 -m src.benchmark --suite standard --duration 300      # full table -> benchmarks/
    python3 -m src.benchmark --model models/yolo11s_int8.engine --streams 4 --duration 60
    python3 -m src.benchmark --trtexec models/yolo11s_fp16.engine models/yolo11s_int8.engine
    python3 -m src.benchmark --fidelity models/yolo11s_fp16.engine models/yolo11s_int8.engine
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install over JetPack

import numpy as np  # noqa: E402
import psutil  # noqa: E402

LOG = logging.getLogger("benchmark")
ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

# label, model, streams, mode, batch
SUITES: dict[str, list[tuple[str, str, int, str, int]]] = {
    "standard": [
        ("YOLO11s PyTorch FP32", "models/yolo11s.pt", 1, "saturate", 1),
        ("YOLO11s TensorRT FP16", "models/yolo11s_fp16.engine", 1, "saturate", 1),
        ("YOLO11s TensorRT INT8", "models/yolo11s_int8.engine", 1, "saturate", 1),
        ("YOLO11s TensorRT INT8", "models/yolo11s_int8.engine", 4, "saturate", 1),
    ],
    "extended": [
        ("YOLO11s TensorRT FP32", "models/yolo11s_fp32.engine", 1, "saturate", 1),
        ("YOLO11s TensorRT INT8 (batch 4)", "models/yolo11s_int8_b4.engine", 4, "saturate", 4),
        ("YOLO11s TensorRT INT8", "models/yolo11s_int8.engine", 4, "live", 1),
    ],
}


# --------------------------------------------------------------------------- #
# Samplers
# --------------------------------------------------------------------------- #
_RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_RE_VIN = re.compile(r"VDD_IN (\d+)mW")
_RE_CPU = re.compile(r"CPU \[([^\]]+)\]")


class TegraStats:
    """Background ``tegrastats`` reader; samples are (monotonic_t, dict)."""

    def __init__(self, interval_ms: int = 500) -> None:
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, dict[str, float]]] = []
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "TegraStats":
        try:
            self._proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            )
        except FileNotFoundError:
            LOG.warning("tegrastats not found; GPU util / power will be blank")
            return self
        self._thread = threading.Thread(target=self._read, name="tegrastats", daemon=True)
        self._thread.start()
        return self

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            s: dict[str, float] = {}
            if m := _RE_RAM.search(line):
                s["ram_used_mb"] = float(m.group(1))
            if m := _RE_GPU.search(line):
                s["gpu_util"] = float(m.group(1))
            if m := _RE_VIN.search(line):
                s["power_w"] = float(m.group(1)) / 1000.0
            if m := _RE_CPU.search(line):
                loads = [float(x.split("%")[0]) for x in m.group(1).split(",") if "%" in x]
                if loads:
                    s["cpu_util"] = float(np.mean(loads))
            if s:
                self.samples.append((time.monotonic(), s))

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def summary(self, t0: float, t1: float) -> dict[str, Optional[float]]:
        window = [s for t, s in self.samples if t0 <= t <= t1]

        def agg(key: str, fn) -> Optional[float]:  # noqa: ANN001
            vals = [s[key] for s in window if key in s]
            return round(float(fn(vals)), 2) if vals else None

        return {
            "gpu_util_avg": agg("gpu_util", np.mean),
            "power_w_avg": agg("power_w", np.mean),
            "power_w_peak": agg("power_w", np.max),
            "cpu_util_avg": agg("cpu_util", np.mean),
            "sys_ram_peak_mb": agg("ram_used_mb", np.max),
            "tegrastats_samples": len(window),
        }


class RssSampler(threading.Thread):
    def __init__(self, period_s: float = 0.25) -> None:
        super().__init__(name="rss", daemon=True)
        self.period_s = period_s
        self.peak_mb = 0.0
        self._halt = threading.Event()
        self._proc = psutil.Process()

    def run(self) -> None:
        while not self._halt.wait(self.period_s):
            self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 2**20)

    def stop(self) -> float:
        self._halt.set()
        self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 2**20)
        return self.peak_mb


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"hostname_arch": platform.machine(), "python": platform.python_version()}
    env["l4t"] = (_read("/etc/nv_tegra_release") or "").split(",")[0:2]
    try:
        q = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout
        env["power_mode"] = (re.search(r"NV Power Mode: (\S+)", q) or [None, None])[1]
    except (OSError, subprocess.TimeoutExpired):
        env["power_mode"] = None
    gpu = next(iter(glob.glob("/sys/class/devfreq/*gpu*")), None)
    if gpu:
        cur, lo, hi = (_read(f"{gpu}/{k}") for k in ("cur_freq", "min_freq", "max_freq"))
        env["gpu_freq_mhz"] = {"cur": int(cur) // 10**6 if cur else None,
                               "min": int(lo) // 10**6 if lo else None,
                               "max": int(hi) // 10**6 if hi else None}
        env["clocks_locked"] = bool(lo and hi and lo == hi)
    try:
        import tensorrt
        import torch
        import ultralytics
        env.update(tensorrt=tensorrt.__version__, torch=torch.__version__, ultralytics=ultralytics.__version__)
    except ImportError:
        pass
    return env


def engine_metadata(model: Path) -> dict[str, Any]:
    if model.suffix != ".engine":
        return {"precision": "fp32", "batch": 1, "backend": "pytorch"}
    with open(model, "rb") as fh:
        n = int.from_bytes(fh.read(4), byteorder="little", signed=True)
        try:
            meta = json.loads(fh.read(n).decode())
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            meta = {}
    return {"precision": meta.get("precision", "?"), "batch": int(meta.get("batch", 1)), "backend": "tensorrt"}


# --------------------------------------------------------------------------- #
# Single benchmark run
# --------------------------------------------------------------------------- #
@dataclass
class RunConfig:
    label: str
    model: str
    streams: int = 1
    mode: str = "saturate"
    batch: int = 1
    duration: float = 300.0
    warmup: float = 10.0
    imgsz: int = 640
    conf: float = 0.25
    config: str = "config/streams.yaml"


@dataclass
class RunResult:
    cfg: RunConfig
    elapsed_s: float = 0.0
    inferences: int = 0
    frames_processed: int = 0
    unique_frames: int = 0
    total_fps: float = 0.0
    per_stream_fps: dict[str, float] = field(default_factory=dict)
    unique_fps: float = 0.0
    inference_ms_mean: float = 0.0
    inference_ms_p50: float = 0.0
    inference_ms_p99: float = 0.0
    pipeline_ms_mean: float = 0.0
    frame_latency_ms_mean: float = 0.0
    frame_latency_ms_p99: float = 0.0
    dets_per_frame: float = 0.0
    peak_rss_mb: float = 0.0
    tegra: dict[str, Any] = field(default_factory=dict)
    reader: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)


def run_benchmark(cfg: RunConfig) -> RunResult:
    import torch
    from ultralytics import YOLO

    from src.gst_reader import MultiStreamReader, load_stream_configs

    model_path = ROOT / cfg.model
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found (run src/export_trt.py)")
    meta = engine_metadata(model_path)
    if meta["backend"] == "tensorrt" and meta["batch"] != cfg.batch:
        raise ValueError(f"{model_path.name} is a static batch-{meta['batch']} engine; pass --batch {meta['batch']}")
    if cfg.batch > 1 and cfg.batch != cfg.streams:
        raise ValueError("batched mode takes one frame per stream: --batch must equal --streams")

    stream_cfgs = load_stream_configs(ROOT / cfg.config)[: cfg.streams]
    if len(stream_cfgs) < cfg.streams:
        raise RuntimeError(f"only {len(stream_cfgs)} enabled streams in {cfg.config}")
    cam_ids = [c.cam_id for c in stream_cfgs]

    model = YOLO(str(model_path), task="detect")
    # rect=False: PyTorch otherwise letterboxes 16:9 frames to 640x384 (Ultralytics'
    # predict default) while static engines get 640x640 - not a like-for-like comparison.
    kw = dict(imgsz=cfg.imgsz, conf=cfg.conf, device=0, verbose=False, half=False, rect=False)

    msr = MultiStreamReader(stream_cfgs).start()
    tegra = TegraStats().start()
    rss = RssSampler()
    try:
        t_wait = time.monotonic() + 15
        while any(msr.read(c) is None for c in cam_ids):
            if time.monotonic() > t_wait:
                raise RuntimeError(f"streams not delivering frames: {msr.stats()}")
            time.sleep(0.1)
        LOG.info("[%s x%d %s] streams up; warming up %.0fs", cfg.label, cfg.streams, cfg.mode, cfg.warmup)

        infer_ms: list[float] = []
        pipe_ms: list[float] = []
        frame_lat_ms: list[float] = []
        dets: list[int] = []
        per_stream: dict[str, int] = defaultdict(int)
        last_seq = {c: -1 for c in cam_ids}
        unique = 0

        def infer(pkts: list) -> None:  # noqa: ANN001
            nonlocal unique
            frames = [p.frame for p in pkts]
            t0 = time.perf_counter()
            res = model.predict(frames if len(frames) > 1 else frames[0], **kw)
            t1 = time.perf_counter()
            if not measuring:
                return
            done = time.monotonic()
            infer_ms.append(res[0].speed["inference"] * len(frames))
            pipe_ms.append((t1 - t0) * 1000)
            for p, r in zip(pkts, res):
                frame_lat_ms.append((done - p.monotonic) * 1000)
                dets.append(len(r.boxes))
                per_stream[p.cam_id] += 1
                if p.seq != last_seq[p.cam_id]:
                    unique += 1
                last_seq[p.cam_id] = p.seq

        measuring = False
        t_start = time.monotonic()
        t_measure = t_start + cfg.warmup
        t_end = t_measure + cfg.duration
        rr = 0
        while True:
            now = time.monotonic()
            if not measuring and now >= t_measure:
                measuring, t_measure = True, now
                t_end = now + cfg.duration
                torch.cuda.reset_peak_memory_stats()
                rss.start()
                LOG.info("measuring for %.0fs ...", cfg.duration)
            if measuring and now >= t_end:
                break

            if cfg.mode == "saturate":
                if cfg.batch > 1:
                    infer([msr.read(c) for c in cam_ids])
                else:
                    infer([msr.read(cam_ids[rr % len(cam_ids)])])
                    rr += 1
                continue

            # live: only frames newer than the last one processed per stream
            if cfg.batch > 1:
                pkts = [msr.read(c, timeout=0.5, newer_than=last_seq[c]) for c in cam_ids]
                if all(pkts):
                    infer(pkts)
                continue
            progressed = False
            for k in range(len(cam_ids)):
                c = cam_ids[(rr + k) % len(cam_ids)]
                pkt = msr.read(c, newer_than=last_seq[c])
                if pkt is not None:
                    infer([pkt])
                    last_seq[c] = pkt.seq
                    progressed = True
            rr += 1
            if not progressed:
                msr.read(cam_ids[0], timeout=0.002, newer_than=last_seq[cam_ids[0]])
        t_stop = time.monotonic()
    finally:
        peak = rss.stop() if rss.is_alive() else 0.0
        tegra.stop()
        reader_stats = {c: s.to_dict() for c, s in msr.stats().items()}
        msr.stop()

    elapsed = t_stop - t_measure
    n_frames = len(frame_lat_ms)
    res = RunResult(
        cfg=cfg,
        elapsed_s=round(elapsed, 2),
        inferences=len(infer_ms),
        frames_processed=n_frames,
        unique_frames=unique,
        total_fps=round(n_frames / elapsed, 1),
        per_stream_fps={c: round(per_stream[c] / elapsed, 1) for c in cam_ids},
        unique_fps=round(unique / elapsed, 1),
        inference_ms_mean=round(float(np.mean(infer_ms)), 2),
        inference_ms_p50=round(float(np.percentile(infer_ms, 50)), 2),
        inference_ms_p99=round(float(np.percentile(infer_ms, 99)), 2),
        pipeline_ms_mean=round(float(np.mean(pipe_ms)), 2),
        frame_latency_ms_mean=round(float(np.mean(frame_lat_ms)), 1),
        frame_latency_ms_p99=round(float(np.percentile(frame_lat_ms, 99)), 1),
        dets_per_frame=round(float(np.mean(dets)), 2),
        peak_rss_mb=round(peak, 1),
        tegra=tegra.summary(t_measure, t_stop),
        reader={c: {k: s[k] for k in ("frames_received", "frames_dropped", "reconnect_count")}
                for c, s in reader_stats.items()},
        env=environment(),
    )
    res.tegra["cuda_peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    LOG.info("%s x%d: %.1f FPS, inference p99 %.2f ms, power %s W",
             cfg.label, cfg.streams, res.total_fps, res.inference_ms_p99, res.tegra.get("power_w_avg"))
    return res


# --------------------------------------------------------------------------- #
# trtexec (pure GPU compute)
# --------------------------------------------------------------------------- #
_RE_GPU_COMPUTE = re.compile(
    r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
    r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms"
)
_RE_QPS = re.compile(r"Throughput: ([\d.]+) qps")


def run_trtexec(engine: Path, duration: int = 20) -> dict[str, Any]:
    from src.export_trt import strip_metadata

    meta = engine_metadata(engine)
    with tempfile.TemporaryDirectory() as tmp:
        plan = strip_metadata(engine, Path(tmp) / "model.plan")
        cmd = [TRTEXEC, f"--loadEngine={plan}", f"--duration={duration}", "--warmUp=2000",
               "--useSpinWait", "--noDataTransfers"]
        LOG.info("trtexec %s (%ds)", engine.name, duration)
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 120).stdout
    m, q = _RE_GPU_COMPUTE.search(out), _RE_QPS.search(out)
    if not m:
        raise RuntimeError(f"could not parse trtexec output for {engine}:\n{out[-2000:]}")
    batch = meta["batch"]
    return {
        "engine": engine.name, "precision": meta["precision"].upper(), "batch": batch,
        "gpu_ms_mean": float(m.group(3)), "gpu_ms_median": float(m.group(4)), "gpu_ms_p99": float(m.group(7)),
        "qps": float(q.group(1)) if q else None,
        "images_per_s": round(float(q.group(1)) * batch, 1) if q else None,
    }


# --------------------------------------------------------------------------- #
# Fidelity vs PyTorch FP32 (no ground truth needed)
# --------------------------------------------------------------------------- #
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def holdout_frames(n_per_video: int = 40) -> list[np.ndarray]:
    """Frames NOT used for calibration (offset from the calibration sampling grid)."""
    import cv2

    calib = {p.stem for p in (ROOT / "data/calib/images").glob("*.jpg")}
    frames: list[np.ndarray] = []
    for video in sorted((ROOT / "videos").glob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = {int(i * total / n_per_video) + 1 for i in range(n_per_video)}
        wanted = {i for i in wanted if f"{video.stem}_{i:05d}" not in calib}
        idx = 0
        while cap.grab():
            if idx in wanted:
                _, f = cap.retrieve()
                frames.append(cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA))
            idx += 1
        cap.release()
    return frames


def fidelity(models: list[Path], reference: Path, conf: float = 0.25, iou_thr: float = 0.5) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    frames = holdout_frames()
    LOG.info("fidelity on %d held-out frames vs %s", len(frames), reference.name)

    def detect(path: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        m = YOLO(str(path), task="detect")
        out = []
        for f in frames:
            r = m.predict(f, imgsz=640, conf=conf, device=0, verbose=False, rect=False)[0].boxes
            out.append((r.xyxy.cpu().numpy(), r.cls.cpu().numpy().astype(int), r.conf.cpu().numpy()))
        return out

    ref = detect(reference)
    rows = []
    for path in models:
        pred = detect(path)
        tp = n_pred = n_ref = 0
        person_tp = person_ref = 0
        dconf: list[float] = []
        for (rb, rc, rs), (pb, pc, ps) in zip(ref, pred):
            n_pred, n_ref = n_pred + len(pb), n_ref + len(rb)
            person_ref += int((rc == 0).sum())
            if len(rb) == 0 or len(pb) == 0:
                continue
            ious = _iou(pb, rb) * (pc[:, None] == rc[None, :])
            used: set[int] = set()
            for i in np.argsort(-ps):  # greedy, highest-confidence prediction first
                j = int(np.argmax(np.where([k not in used for k in range(len(rb))], ious[i], -1)))
                if ious[i, j] >= iou_thr and j not in used:
                    used.add(j)
                    tp += 1
                    person_tp += int(rc[j] == 0)
                    dconf.append(abs(float(ps[i]) - float(rs[j])))
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_ref if n_ref else 0.0
        rows.append({
            "model": path.name,
            "precision_vs_ref": round(precision, 3),
            "recall_vs_ref": round(recall, 3),
            "f1_vs_ref": round(2 * precision * recall / (precision + recall + 1e-9), 3),
            "person_recall_vs_ref": round(person_tp / person_ref, 3) if person_ref else None,
            "mean_abs_conf_delta": round(float(np.mean(dconf)), 4) if dconf else None,
            "dets": n_pred, "ref_dets": n_ref, "frames": len(frames),
        })
        LOG.info("  %s: P=%.3f R=%.3f", path.name, precision, recall)
    return rows


# --------------------------------------------------------------------------- #
# Suite + report
# --------------------------------------------------------------------------- #
def run_in_subprocess(cfg: RunConfig, out_json: Path) -> dict[str, Any]:
    """Fresh process per config: clean CUDA context and an honest peak-RSS figure."""
    cmd = [sys.executable, "-m", "src.benchmark", "--model", cfg.model, "--streams", str(cfg.streams),
           "--mode", cfg.mode, "--batch", str(cfg.batch), "--duration", str(cfg.duration),
           "--warmup", str(cfg.warmup), "--label", cfg.label, "--json", str(out_json)]
    LOG.info("=== %s | %d stream(s) | %s | batch %d ===", cfg.label, cfg.streams, cfg.mode, cfg.batch)
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"benchmark failed for {cfg.label} ({cfg.model})")
    return json.loads(out_json.read_text())


def _fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_report(runs: list[dict], trt_rows: list[dict], fid_rows: list[dict], out: Path, duration: float) -> None:
    env = runs[0]["env"] if runs else environment()
    gf = env.get("gpu_freq_mhz") or {}
    lines = [
        "# Benchmark Results — YOLO11s on Jetson Orin Nano Super",
        "",
        f"_Generated {time.strftime('%Y-%m-%d %H:%M')} by `python3 -m src.benchmark`._",
        "",
        "| Environment | |",
        "|---|---|",
        f"| L4T | {' '.join(env.get('l4t', [])).replace('# ', '')} |",
        f"| Power mode | {env.get('power_mode')} (GPU {gf.get('min')}–{gf.get('max')} MHz, "
        f"clocks locked: {env.get('clocks_locked')}) |",
        f"| TensorRT / PyTorch / Ultralytics | {env.get('tensorrt')} / {env.get('torch')} / {env.get('ultralytics')} |",
        "| Input | N × RTSP 1080p30 H.264 → NVDEC → VIC resize 1280×720 → letterbox 640×640 |",
        f"| Duration | {duration:.0f} s measured per row (after warm-up), fresh process per row |",
        "",
        "## End-to-end throughput (live RTSP decode + inference + NMS)",
        "",
        "| Model & Precision | Streams | Mode | Total FPS | Per-Stream FPS | Inference mean / p99 (ms) "
        "| Frame latency p99 (ms) | Peak RSS (MB) | Sys RAM peak (MB) | GPU util (%) | Avg Power (W) | Dets/frame |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        c, t = r["cfg"], r["tegra"]
        per = list(r["per_stream_fps"].values())
        per_s = _fmt(float(np.mean(per))) if len(per) > 1 else _fmt(per[0])
        mode = c["mode"] + (f", batch {c['batch']}" if c["batch"] > 1 else "")
        lines.append(
            f"| {c['label']} | {c['streams']} | {mode} | {_fmt(r['total_fps'])} | {per_s} | "
            f"{_fmt(r['inference_ms_mean'], 2)} / {_fmt(r['inference_ms_p99'], 2)} | "
            f"{_fmt(r['frame_latency_ms_p99'])} | {_fmt(r['peak_rss_mb'], 0)} | {_fmt(t.get('sys_ram_peak_mb'), 0)} | "
            f"{_fmt(t.get('gpu_util_avg'), 0)} | {_fmt(t.get('power_w_avg'), 2)} | {_fmt(r['dets_per_frame'], 2)} |"
        )
    if trt_rows:
        lines += [
            "",
            "## Pure GPU compute (`trtexec`, batch as built, no host↔device copies)",
            "",
            "| Engine | Precision | Batch | GPU compute mean (ms) | median (ms) | p99 (ms) | Images/s |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in trt_rows:
            lines.append(f"| `{t['engine']}` | {t['precision']} | {t['batch']} | {t['gpu_ms_mean']:.2f} | "
                         f"{t['gpu_ms_median']:.2f} | {t['gpu_ms_p99']:.2f} | {_fmt(t['images_per_s'])} |")
    if fid_rows:
        lines += [
            "",
            "## Detection fidelity vs PyTorch FP32 (held-out frames, IoU ≥ 0.5, same class)",
            "",
            "| Model | Precision | Recall | F1 | Person recall | Mean \\|Δconf\\| | Detections (model / ref) |",
            "|---|---|---|---|---|---|---|",
        ]
        for f in fid_rows:
            lines.append(f"| `{f['model']}` | {f['precision_vs_ref']:.3f} | {f['recall_vs_ref']:.3f} | "
                         f"{f['f1_vs_ref']:.3f} | {_fmt(f['person_recall_vs_ref'], 3)} | "
                         f"{_fmt(f['mean_abs_conf_delta'], 4)} | {f['dets']} / {f['ref_dets']} |")
    lines += [
        "",
        "## How to read this",
        "",
        "* **saturate** rows run inference back-to-back on the newest frame of each stream (frames may "
        "repeat), i.e. pipeline *capacity*. **live** rows only process new frames (≤ 30 FPS per camera) "
        "and give real camera-to-result latency.",
        "* **Inference** = model forward incl. input/output copies (CUDA-synchronised). "
        "**Frame latency** = appsink arrival → detections ready (queueing + pre-process + inference + NMS).",
        "* **Peak RSS** is the process; on Jetson, GPU memory is unified and largely outside RSS, so "
        "**Sys RAM peak** (tegrastats, whole board) is the safer capacity figure.",
        "* **Power** = `VDD_IN` (total module input) from tegrastats.",
        "* **Fidelity** has no ground-truth labels: it measures how closely each engine reproduces the "
        "PyTorch FP32 detections, which isolates quantisation error from model error.",
        "",
        "Raw per-run JSON: `benchmarks/raw/`.",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    LOG.info("report -> %s", out)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", nargs="+", choices=list(SUITES), help="run predefined configs and write report")
    ap.add_argument("--model", help="single run: .pt or .engine path (relative to repo root)")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--mode", choices=("saturate", "live"), default="saturate")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--duration", type=float, default=300.0, help="measured seconds per run (default 5 min)")
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--json", type=Path, help="single run: write result JSON here")
    ap.add_argument("--trtexec", nargs="*", type=Path, help="engines for pure GPU-compute timing")
    ap.add_argument("--fidelity", nargs="*", type=Path, help="models to compare against PyTorch FP32")
    ap.add_argument("--reference", type=Path, default=Path("models/yolo11s.pt"))
    ap.add_argument("--output", type=Path, default=BENCH_DIR / "results.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    logging.getLogger("src.gst_reader").setLevel(logging.WARNING)

    if args.model:  # single run (also how the suite invokes each row)
        cfg = RunConfig(label=args.label or Path(args.model).stem, model=args.model, streams=args.streams,
                        mode=args.mode, batch=args.batch, duration=args.duration, warmup=args.warmup)
        result = asdict(run_benchmark(cfg))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=2))
        else:
            print(json.dumps({k: v for k, v in result.items() if k not in ("env", "cfg")}, indent=2))
        return 0

    runs: list[dict] = []
    for suite in args.suite or []:
        for label, model, streams, mode, batch in SUITES[suite]:
            if not (ROOT / model).exists():
                LOG.warning("skipping %s: %s not built", label, model)
                continue
            cfg = RunConfig(label=label, model=model, streams=streams, mode=mode, batch=batch,
                            duration=args.duration, warmup=args.warmup)
            tag = f"{Path(model).stem}_{streams}s_{mode}_b{batch}"
            runs.append(run_in_subprocess(cfg, BENCH_DIR / "raw" / f"{tag}.json"))

    trt_rows = [run_trtexec(ROOT / e) for e in (args.trtexec or [])]
    fid_rows = fidelity([ROOT / m for m in args.fidelity], ROOT / args.reference) if args.fidelity else []
    if trt_rows or fid_rows:
        (BENCH_DIR / "raw").mkdir(parents=True, exist_ok=True)
        (BENCH_DIR / "raw" / "trtexec_fidelity.json").write_text(
            json.dumps({"trtexec": trt_rows, "fidelity": fid_rows}, indent=2))
    if not (runs or trt_rows or fid_rows):
        ap.error("nothing to do: pass --suite, --model, --trtexec or --fidelity")
    write_report(runs, trt_rows, fid_rows, args.output, args.duration)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
