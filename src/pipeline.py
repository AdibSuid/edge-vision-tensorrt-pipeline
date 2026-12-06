"""Multi-stream orchestrator: NVDEC ingest -> batched TensorRT YOLO -> ByteTrack -> zones -> MQTT.

Loop (one iteration = one inference call)::

    gather newest unseen frame from each stream (wait <= gather_timeout_s)
      -> GPU letterbox + batch-4 INT8 TensorRT + GPU NMS (src/detector.py); empty slots
         of the static batch are padded, so a dead/slow stream never stalls the rest
      -> per camera: ByteTrack -> zone state machine -> vision/alerts/{cam_id}
    background: vision/health every health_interval_s, vision/status (LWT) online/offline

Usage::

    python3 -m src.pipeline                                   # headless, publishes MQTT
    python3 -m src.pipeline --save-demo demo.mp4 --duration 60
    python3 -m src.pipeline --display                         # 2x2 annotated grid window
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install over JetPack

import cv2  # noqa: E402  (drawing / demo writing only; capture is GStreamer)
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402

from src.gst_reader import FramePacket, MultiStreamReader, StreamConfig, load_stream_configs  # noqa: E402
from src.tracker_zones import (  # noqa: E402
    CameraAnalytics, TrackerSettings, ZoneConfig, ZoneEvent, iso_utc, zones_from_config,
)

LOG = logging.getLogger("pipeline")
ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# MQTT
# --------------------------------------------------------------------------- #
class MqttPublisher:
    """paho-mqtt v2 client with background network loop, auto-reconnect and an LWT.

    Alerts are QoS 1 (at-least-once; the API de-duplicates on ``event_id``).
    Health is QoS 0 + retained so a freshly started subscriber gets the latest
    snapshot immediately. ``{prefix}/status`` is ``online``/``offline`` (retained;
    ``offline`` is also the Last Will if the pipeline dies without a clean exit).
    """

    def __init__(self, host: str, port: int, prefix: str, client_id: str) -> None:
        import paho.mqtt.client as mqtt

        self.prefix = prefix.rstrip("/")
        self.host, self.port = host, port
        self.connected = threading.Event()
        self.published = 0
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=True)
        self.client.will_set(f"{self.prefix}/status", "offline", qos=1, retain=True)
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.max_queued_messages_set(1000)  # bounded buffer while the broker is down
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

    def _on_connect(self, client, _userdata, _flags, reason_code, _props) -> None:  # noqa: ANN001
        if reason_code.is_failure:
            LOG.error("MQTT connect refused: %s", reason_code)
            return
        self.connected.set()
        client.publish(f"{self.prefix}/status", "online", qos=1, retain=True)
        LOG.info("MQTT connected to %s:%d", self.host, self.port)

    def _on_disconnect(self, _client, _userdata, _flags, reason_code, _props) -> None:  # noqa: ANN001
        self.connected.clear()
        if reason_code != 0:
            LOG.warning("MQTT disconnected (%s); auto-reconnecting", reason_code)

    def start(self) -> "MqttPublisher":
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()
        if not self.connected.wait(5.0):
            LOG.warning("MQTT broker %s:%d not reachable yet; continuing, messages will queue",
                        self.host, self.port)
        return self

    def publish(self, subtopic: str, payload: dict[str, Any], qos: int = 0, retain: bool = False) -> None:
        self.client.publish(f"{self.prefix}/{subtopic}", json.dumps(payload, separators=(",", ":")),
                            qos=qos, retain=retain)
        self.published += 1

    def stop(self) -> None:
        try:
            if self.connected.is_set():
                self.client.publish(f"{self.prefix}/status", "offline", qos=1, retain=True).wait_for_publish(2.0)
            self.client.disconnect()
        except (RuntimeError, ValueError) as exc:
            LOG.debug("MQTT shutdown: %s", exc)
        self.client.loop_stop()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class Metrics:
    """Thread-safe rolling metrics (written by the inference loop, read by the health thread)."""

    def __init__(self, cam_ids: list[str], window_s: float = 5.0) -> None:
        self.window_s = window_s
        self._lock = threading.Lock()
        self._frames: dict[str, deque[float]] = {c: deque(maxlen=4000) for c in cam_ids}
        self._infer: deque[tuple[float, float]] = deque(maxlen=4000)
        self.alerts_total = 0
        self.started = time.monotonic()

    def record_batch(self, cams: list[str], infer_ms: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._infer.append((now, infer_ms))
            for c in cams:
                self._frames[c].append(now)

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            lo = now - self.window_s
            fps = {c: sum(1 for t in d if t >= lo) / self.window_s for c, d in self._frames.items()}
            inf = [ms for t, ms in self._infer if t >= lo]
        return {
            "processed_fps": {c: round(v, 1) for c, v in fps.items()},
            "total_fps": round(sum(fps.values()), 1),
            "inference_mean_ms": round(float(np.mean(inf)), 2) if inf else None,
            "inference_p99_ms": round(float(np.percentile(inf, 99)), 2) if inf else None,
            "uptime_s": round(now - self.started, 1),
        }


# --------------------------------------------------------------------------- #
# Rendering (only when --display / --save-demo)
# --------------------------------------------------------------------------- #
TILE_W, TILE_H = 640, 360


def _color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(x) for x in rng.integers(80, 255, 3))


def draw_tile(frame: np.ndarray, cam_id: str, dets: Any, zones: list[ZoneConfig],
              occupancy: dict[str, list[int]], names: dict[int, str], fps: float,
              alert_text: Optional[str]) -> np.ndarray:
    tile = cv2.resize(frame, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    sx, sy = TILE_W / frame.shape[1], TILE_H / frame.shape[0]
    overlay = tile.copy()
    for z in zones:
        pts = (np.asarray(z.polygon) * [TILE_W, TILE_H]).astype(np.int32)
        hot = bool(occupancy.get(z.name))
        col = (0, 0, 255) if hot else (0, 200, 255)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(tile, [pts], True, col, 2, cv2.LINE_AA)
        x, y = pts.min(axis=0)
        cv2.putText(tile, f"{z.name} ({len(occupancy.get(z.name, []))})", (int(x) + 4, int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    tile = cv2.addWeighted(overlay, 0.18, tile, 0.82, 0)
    if dets is not None and len(dets):
        for (x1, y1, x2, y2), cls, conf, tid in zip(dets.xyxy, dets.class_id, dets.confidence, dets.tracker_id):
            p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
            col = _color(int(tid))
            cv2.rectangle(tile, p1, p2, col, 2)
            label = f"#{int(tid)} {names[int(cls)]} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(tile, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), col, -1)
            cv2.putText(tile, label, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                        cv2.LINE_AA)
            cv2.circle(tile, ((p1[0] + p2[0]) // 2, p2[1]), 3, col, -1)  # zone anchor
    cv2.rectangle(tile, (0, 0), (TILE_W, 24), (0, 0, 0), -1)
    cv2.putText(tile, f"{cam_id}  {fps:4.1f} FPS", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    if alert_text:
        cv2.rectangle(tile, (0, 0), (TILE_W - 1, TILE_H - 1), (0, 0, 255), 4)
        cv2.putText(tile, alert_text, (TILE_W - 8 - 9 * len(alert_text), 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255), 2, cv2.LINE_AA)
    return tile


def make_grid(tiles: list[np.ndarray], footer: str) -> np.ndarray:
    blank = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    t = (tiles + [blank] * 4)[:4]
    grid = np.vstack([np.hstack(t[:2]), np.hstack(t[2:])])
    cv2.rectangle(grid, (0, grid.shape[0] - 22), (grid.shape[1], grid.shape[0]), (0, 0, 0), -1)
    cv2.putText(grid, footer, (8, grid.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1, cv2.LINE_AA)
    return grid


class Renderer(threading.Thread):
    """Draws the 2x2 grid and writes/shows it off the inference thread.

    The inference loop hands over a cheap snapshot (frame references, tracked
    detections, zone occupancy) at most ``fps`` times per second; drawing, the
    CPU mp4 encode (Orin Nano has no NVENC) and ``imshow`` happen here.
    OpenCV releases the GIL in resize/blend/encode, so this overlaps inference.
    """

    def __init__(self, cam_ids: list[str], zones: dict[str, list[ZoneConfig]], names: dict[int, str],
                 fps: float, save_path: Optional[Path], display: bool) -> None:
        super().__init__(name="renderer", daemon=True)
        self.cam_ids, self.zones, self.names = cam_ids, zones, names
        self.period = 1.0 / fps
        self.display = display
        self.writer = None
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                          (TILE_W * 2, TILE_H * 2))
            if not self.writer.isOpened():
                raise RuntimeError(f"cannot open video writer for {save_path}")
        self._cond = threading.Condition()
        self._state: Optional[dict[str, Any]] = None
        self._next_due = 0.0
        self._halt = threading.Event()
        self.quit_requested = threading.Event()
        self.frames_written = 0

    def due(self) -> bool:
        return time.monotonic() >= self._next_due

    def submit(self, state: dict[str, Any]) -> None:
        with self._cond:
            self._state = state
            self._next_due = time.monotonic() + self.period
            self._cond.notify()

    def run(self) -> None:
        while not self._halt.is_set():
            with self._cond:
                while self._state is None and not self._halt.is_set():
                    self._cond.wait(0.2)
                state, self._state = self._state, None
            if state is None:
                continue
            try:
                grid = self._draw(state)
                if self.writer is not None:
                    self.writer.write(grid)
                    self.frames_written += 1
                if self.display:
                    cv2.imshow("edge-vision", grid)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        self.quit_requested.set()
            except Exception:  # rendering must never take the pipeline down
                LOG.exception("render failed")

    def _draw(self, st: dict[str, Any]) -> np.ndarray:
        tiles = []
        for c in self.cam_ids:
            if c not in st["latest"]:
                tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))
                continue
            frame, dets = st["latest"][c]
            tiles.append(draw_tile(frame, c, dets, self.zones[c], st["occupancy"][c], self.names,
                                   st["fps"].get(c, 0.0), st["alerts"].get(c)))
        return make_grid(tiles, st["footer"])

    def stop(self) -> None:
        self._halt.set()
        with self._cond:
            self._cond.notify()
        self.join(timeout=5)
        if self.writer is not None:
            self.writer.release()
        if self.display:
            cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PipelineSettings:
    model: str
    imgsz: int = 640
    conf: float = 0.35
    detect_classes: tuple[str, ...] = ("person", "car", "truck")
    gather_timeout_s: float = 0.04
    tracker: Optional[TrackerSettings] = None
    enter_frames: int = 2
    exit_frames: int = 5
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    topic_prefix: str = "vision"
    health_interval_s: float = 5.0


def load_settings(path: Path, overrides: dict[str, Any]) -> tuple[PipelineSettings, list[StreamConfig]]:
    doc = yaml.safe_load(path.read_text()) or {}
    p, m = doc.get("pipeline") or {}, doc.get("mqtt") or {}
    zones_cfg = p.get("zones") or {}
    settings = PipelineSettings(
        model=str(p.get("model", "models/yolo11s_int8_b4.engine")),
        imgsz=int(p.get("imgsz", 640)),
        conf=float(p.get("conf", 0.35)),
        detect_classes=tuple(p.get("detect_classes") or ()),
        gather_timeout_s=float(p.get("gather_timeout_s", 0.04)),
        tracker=TrackerSettings(**(p.get("tracker") or {})),
        enter_frames=int(zones_cfg.get("enter_frames", 2)),
        exit_frames=int(zones_cfg.get("exit_frames", 5)),
        mqtt_host=str(m.get("host", "localhost")),
        mqtt_port=int(m.get("port", 1883)),
        topic_prefix=str(m.get("topic_prefix", "vision")),
        health_interval_s=float(m.get("health_interval_s", 5.0)),
    )
    only = overrides.pop("streams", None)
    for k, v in overrides.items():
        if v is not None:
            setattr(settings, k, v)
    return settings, load_stream_configs(path, only)


class Pipeline:
    def __init__(self, settings: PipelineSettings, streams: list[StreamConfig], *, use_mqtt: bool = True,
                 display: bool = False, save_demo: Optional[Path] = None, demo_fps: float = 15.0) -> None:
        if not streams:
            raise RuntimeError("no enabled streams")
        self.s = settings
        self.stream_cfgs = streams
        self.cam_ids = [c.cam_id for c in streams]
        self.stop_evt = threading.Event()
        self.display = display
        self.save_demo = save_demo
        self.demo_fps = demo_fps
        self.metrics = Metrics(self.cam_ids, window_s=settings.health_interval_s)
        self.mqtt = (MqttPublisher(settings.mqtt_host, settings.mqtt_port, settings.topic_prefix,
                                   client_id=f"edge-vision-pipeline-{os.getpid()}") if use_mqtt else None)
        self.analytics: dict[str, CameraAnalytics] = {}
        self.zones: dict[str, list[ZoneConfig]] = {}
        for c in streams:
            zones = zones_from_config(c.extra.get("zones"), float(c.extra.get("alert_cooldown_s", 30.0)))
            self.zones[c.cam_id] = zones
            self.analytics[c.cam_id] = CameraAnalytics(c.cam_id, zones, settings.tracker,
                                                       settings.enter_frames, settings.exit_frames)
        self._recent_alerts: dict[str, tuple[float, str]] = {}
        self._batch = 1
        self._proc = psutil.Process()

    # ---------------- model ---------------- #
    def _load_model(self) -> Any:
        from src.detector import GpuYoloDetector

        path = ROOT / self.s.model
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; build it with: python3 -m src.export_trt --precision int8"
                                    " --batch-size 4")
        det = GpuYoloDetector(path, imgsz=self.s.imgsz, conf=self.s.conf)
        det.set_classes(self.s.detect_classes)
        self._batch = det.batch or len(self.cam_ids)
        LOG.info("model %s (batch %s) for %d stream(s); classes=%s", path.name, det.batch or "dynamic",
                 len(self.cam_ids), self.s.detect_classes or "all")
        return det

    # ---------------- frame gathering ---------------- #
    def _gather(self, msr: MultiStreamReader, last_seq: dict[str, int], want: int) -> list[FramePacket]:
        """Newest unseen frame per stream; returns once `want` are ready or the timeout
        (counted from the first fresh frame) expires, so a dead stream never blocks others."""
        got: dict[str, FramePacket] = {}
        deadline: Optional[float] = None
        while not self.stop_evt.is_set():
            for c in self.cam_ids:
                if c not in got:
                    p = msr.read(c, newer_than=last_seq[c])
                    if p is not None:
                        got[c] = p
            now = time.monotonic()
            if got and deadline is None:
                deadline = now + self.s.gather_timeout_s
            if len(got) >= want or (deadline is not None and now >= deadline):
                break
            # block briefly on any stream still missing a fresh frame
            missing = next(c for c in self.cam_ids if c not in got)
            p = msr.read(missing, timeout=0.003, newer_than=last_seq[missing])
            if p is not None:
                got[missing] = p
        for c, p in got.items():
            last_seq[c] = p.seq
        return list(got.values())

    # ---------------- health ---------------- #
    def health_payload(self, msr: MultiStreamReader) -> dict[str, Any]:
        snap = self.metrics.snapshot()
        rstats = msr.stats()
        streams = {}
        for c, st in rstats.items():
            streams[c] = {
                "connected": st.connected,
                "ingest_fps": st.fps,
                "processed_fps": snap["processed_fps"].get(c, 0.0),
                "frames_received": st.frames_received,
                "frames_dropped": st.frames_dropped,
                "reconnect_count": st.reconnect_count,
                "last_frame_age_s": st.last_frame_age_s,
                "last_error": st.last_error,
                "zone_occupancy": {z: len(t) for z, t in self.analytics[c].zones.occupancy().items()},
            }
        return {
            "timestamp": iso_utc(time.time()),
            "total_fps": snap["total_fps"],
            "inference_p99_ms": snap["inference_p99_ms"],
            "active_streams": sum(1 for s in rstats.values() if s.connected),
            "reconnect_count": sum(s.reconnect_count for s in rstats.values()),
            "rss_memory_mb": round(self._proc.memory_info().rss / 2**20, 1),
            "inference_mean_ms": snap["inference_mean_ms"],
            "batch_size": self._batch,
            "model": Path(self.s.model).name,
            "uptime_s": snap["uptime_s"],
            "alerts_total": self.metrics.alerts_total,
            "streams": streams,
        }

    def _health_loop(self, msr: MultiStreamReader) -> None:
        while not self.stop_evt.wait(self.s.health_interval_s):
            try:
                payload = self.health_payload(msr)
                if self.mqtt:
                    self.mqtt.publish("health", payload, qos=0, retain=True)
                LOG.info("health: %.1f FPS total, infer p99 %s ms, %d/%d streams, rss %.0f MB, alerts %d",
                         payload["total_fps"], payload["inference_p99_ms"], payload["active_streams"],
                         len(self.cam_ids), payload["rss_memory_mb"], payload["alerts_total"])
            except Exception:  # health must never kill the pipeline
                LOG.exception("health publish failed")

    # ---------------- events ---------------- #
    def _emit(self, ev: ZoneEvent) -> None:
        self.metrics.alerts_total += 1
        self._recent_alerts[ev.cam_id] = (time.monotonic(), f"ALERT {ev.zone_name} #{ev.tracker_id}")
        LOG.info("ALERT %s/%s tracker #%d %s (%.2f) event_id=%s", ev.cam_id, ev.zone_name, ev.tracker_id,
                 ev.class_name, ev.confidence, ev.event_id)
        if self.mqtt:
            self.mqtt.publish(f"alerts/{ev.cam_id}", ev.to_dict(), qos=1, retain=False)

    # ---------------- main loop ---------------- #
    def run(self, duration: float = 0.0) -> int:
        detector = self._load_model()
        if self.display and not os.environ.get("DISPLAY"):
            LOG.warning("--display requested but no $DISPLAY; disabling window")
            self.display = False
        renderer: Optional[Renderer] = None
        if self.display or self.save_demo is not None:
            renderer = Renderer(self.cam_ids, self.zones, detector.names, self.demo_fps, self.save_demo,
                                self.display)
            renderer.start()

        if self.mqtt:
            self.mqtt.start()
        msr = MultiStreamReader(self.stream_cfgs).start()
        health = threading.Thread(target=self._health_loop, args=(msr,), name="health", daemon=True)
        health.start()

        last_seq = {c: -1 for c in self.cam_ids}
        latest: dict[str, tuple[np.ndarray, Any]] = {}
        t_end = time.monotonic() + duration if duration > 0 else float("inf")
        want = min(self._batch, len(self.cam_ids))
        try:
            while not self.stop_evt.is_set() and time.monotonic() < t_end:
                pkts = self._gather(msr, last_seq, want)
                if not pkts:
                    continue
                for i in range(0, len(pkts), self._batch):
                    chunk = pkts[i:i + self._batch]
                    results, timing = detector([p.frame for p in chunk])
                    self.metrics.record_batch([p.cam_id for p in chunk], timing.inference_ms)
                    for p, d in zip(chunk, results):
                        dets, events = self.analytics[p.cam_id].process(
                            d.xyxy, d.confidence, d.class_id, d.frame_size, detector.names, p.timestamp)
                        for ev in events:
                            self._emit(ev)
                        if renderer is not None:
                            latest[p.cam_id] = (p.frame, dets)

                if renderer is not None and renderer.due():
                    renderer.submit(self._render_state(latest))
                    if renderer.quit_requested.is_set():
                        break
        finally:
            self.stop_evt.set()
            health.join(timeout=2)
            final = self.health_payload(msr)
            msr.stop()
            if renderer is not None:
                renderer.stop()
                if self.save_demo is not None:
                    LOG.info("demo video -> %s (%d frames)", self.save_demo, renderer.frames_written)
            if self.mqtt:
                self.mqtt.publish("health", final, qos=0, retain=True)
                self.mqtt.stop()
            LOG.info("stopped: %d alerts, %d suppressed re-entries", self.metrics.alerts_total,
                     sum(a.zones.events_suppressed for a in self.analytics.values()))
        return 0

    def _render_state(self, latest: dict[str, tuple[np.ndarray, Any]]) -> dict[str, Any]:
        """Cheap snapshot for the renderer thread (frames are immutable per packet)."""
        snap = self.metrics.snapshot()
        now = time.monotonic()
        alerts = {c: t for c, (ts, t) in self._recent_alerts.items() if now - ts < 2.0}
        footer = (f"{Path(self.s.model).name} | {snap['total_fps']:.1f} FPS total | "
                  f"infer p99 {snap['inference_p99_ms']} ms | alerts {self.metrics.alerts_total}")
        return {
            "latest": dict(latest),
            "occupancy": {c: a.zones.occupancy() for c, a in self.analytics.items()},
            "fps": snap["processed_fps"],
            "alerts": alerts,
            "footer": footer,
        }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "streams.yaml")
    ap.add_argument("--model", help="override pipeline.model (.engine or .pt)")
    ap.add_argument("--streams", nargs="*", help="cam_ids to run (default: all enabled)")
    ap.add_argument("--conf", type=float)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to run (0 = until Ctrl-C)")
    ap.add_argument("--display", action="store_true", help="show 2x2 annotated grid")
    ap.add_argument("--save-demo", type=Path, help="write annotated 2x2 grid video (mp4)")
    ap.add_argument("--demo-fps", type=float, default=10.0, help="renderer sustains ~11 FPS on Orin Nano (CPU mp4 encode)")
    ap.add_argument("--no-mqtt", action="store_true")
    ap.add_argument("--mqtt-host")
    ap.add_argument("--mqtt-port", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("src.gst_reader").setLevel(logging.INFO if args.verbose else logging.WARNING)

    settings, streams = load_settings(args.config, {
        "model": args.model, "conf": args.conf, "mqtt_host": args.mqtt_host, "mqtt_port": args.mqtt_port,
        "streams": args.streams or None,
    })
    pipe = Pipeline(settings, streams, use_mqtt=not args.no_mqtt, display=args.display,
                    save_demo=args.save_demo, demo_fps=args.demo_fps)
    signal.signal(signal.SIGINT, lambda *_: pipe.stop_evt.set())
    signal.signal(signal.SIGTERM, lambda *_: pipe.stop_evt.set())
    return pipe.run(args.duration)


if __name__ == "__main__":
    sys.exit(main())
