"""Threaded, hardware-decoded GStreamer stream reader with automatic reconnection.

Design
------
* One :class:`GstStreamReader` thread per camera. Each owns its own GStreamer
  pipeline, so a failing camera can never stall or crash the others.
* Decode path is 100 % Jetson hardware:
  ``rtspsrc -> rtph26Xdepay -> h26Xparse -> nvv4l2decoder (NVDEC)
  -> nvvidconv (VIC: NV12->BGRx + optional resize) -> appsink``.
  The CPU ``videoconvert`` stage is deliberately omitted: dropping the 4th byte
  of BGRx is done during the single NumPy copy we need anyway.
* ``appsink drop=true max-buffers=1 sync=false``: only the newest frame is kept;
  slow inference never back-pressures RTSP ingestion (no latency drift).
* GStreamer is driven through PyGObject (``gi.repository.Gst``) rather than
  ``cv2.VideoCapture(..., CAP_GSTREAMER)``. This avoids depending on an OpenCV
  build with GStreamer enabled (pip's ``opencv-python`` wheel has it disabled),
  and gives us the pipeline bus, so EOS/errors trigger reconnection immediately
  instead of waiting for a read timeout.
* A watchdog on the bus loop tears the pipeline down (state NULL, references
  dropped) on EOS, error, or a stall longer than ``stall_timeout_s``, waits
  with capped exponential backoff, and rebuilds it.

Run standalone to verify ingestion::

    python3 -m src.gst_reader --config config/streams.yaml --duration 30 --snapshot-dir snapshots
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import re
import signal
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import yaml

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

LOG = logging.getLogger(__name__)

SourceType = Literal["rtsp", "usb"]
Codec = Literal["auto", "h264", "h265"]
UsbFormat = Literal["mjpeg", "raw"]

# RTP encoding-name (from SDP) -> (depayloader, parser)
_RTP_CHAINS: dict[str, tuple[str, str]] = {
    "H264": ("rtph264depay", "h264parse"),
    "H265": ("rtph265depay", "h265parse"),
}
_CODEC_TO_ENCODING: dict[str, str] = {"h264": "H264", "h265": "H265"}

_GST_INIT_LOCK = threading.Lock()
_M_ARENA_MAX = -8  # glibc mallopt() parameter id


def _limit_malloc_arenas(default: int = 2) -> None:
    """Cap glibc malloc arenas (honours an explicit ``MALLOC_ARENA_MAX`` env var).

    GStreamer spawns fresh streaming threads for every rebuilt pipeline, and
    glibc may hand each new thread a new 64 MB arena. With multi-MB frame
    allocations, that fragments into steadily rising RSS across reconnects
    (measured on Orin Nano: +149 MB over 8 restarts x 3 streams uncapped vs
    +22 MB with 2 arenas, plateauing). Must run before worker threads start.
    """
    if os.environ.get("MALLOC_ARENA_MAX"):
        return  # glibc already applied the env var at process start
    try:
        libc = ctypes.CDLL("libc.so.6")
        if libc.mallopt(_M_ARENA_MAX, default) != 1:
            LOG.debug("mallopt(M_ARENA_MAX) rejected")
    except (OSError, AttributeError):  # non-glibc platform
        pass


_limit_malloc_arenas()


def _ensure_gst_init() -> None:
    with _GST_INIT_LOCK:
        if not Gst.is_initialized():
            Gst.init(None)


def redact_url(url: str) -> str:
    """Hide the password in ``rtsp://user:pass@host`` URLs before logging."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable url>"
    if parts.password is None:
        return url
    netloc = f"{parts.username}:***@{parts.hostname}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit(parts._replace(netloc=netloc))


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StreamConfig:
    """Per-stream ingest settings (see ``config/streams.yaml``)."""

    cam_id: str
    source: SourceType = "rtsp"
    url: Optional[str] = None
    codec: Codec = "auto"
    latency_ms: int = 100
    device: str = "/dev/video0"
    usb_format: UsbFormat = "mjpeg"
    capture_size: Optional[tuple[int, int]] = None
    capture_fps: Optional[int] = None
    output_size: Optional[tuple[int, int]] = None
    stall_timeout_s: float = 3.0
    connect_timeout_s: float = 6.0
    reconnect_backoff_s: float = 1.0
    reconnect_backoff_max_s: float = 4.0
    extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.source not in ("rtsp", "usb"):
            raise ValueError(f"[{self.cam_id}] unknown source {self.source!r}")
        if self.source == "rtsp" and not self.url:
            raise ValueError(f"[{self.cam_id}] rtsp source requires 'url'")
        if self.codec not in ("auto", "h264", "h265"):
            raise ValueError(f"[{self.cam_id}] codec must be auto|h264|h265")
        if self.usb_format not in ("mjpeg", "raw"):
            raise ValueError(f"[{self.cam_id}] usb_format must be mjpeg|raw")
        if self.stall_timeout_s <= 0 or self.reconnect_backoff_s <= 0:
            raise ValueError(f"[{self.cam_id}] timeouts must be > 0")

    @property
    def display_source(self) -> str:
        return redact_url(self.url or "") if self.source == "rtsp" else self.device


_ENV_PATTERN = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*")
_STREAM_KEYS = {f for f in StreamConfig.__dataclass_fields__ if f != "extra"}


def _as_size(value: Any, key: str) -> Optional[tuple[int, int]]:
    if value is None:
        return None
    if not (isinstance(value, (list, tuple)) and len(value) == 2):
        raise ValueError(f"{key} must be [width, height] or null, got {value!r}")
    w, h = int(value[0]), int(value[1])
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise ValueError(f"{key} must be positive even integers, got {value!r}")
    return (w, h)


def load_stream_configs(
    path: str | Path, only: Optional[list[str]] = None
) -> list[StreamConfig]:
    """Load enabled streams from YAML, merging ``defaults`` and expanding ``${ENV}``.

    Streams with unresolved environment variables or invalid settings are
    skipped with an error log so the remaining streams still start.
    """
    with open(path, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    defaults: dict[str, Any] = doc.get("defaults") or {}
    configs: list[StreamConfig] = []

    for raw in doc.get("streams") or []:
        merged = {**defaults, **raw}
        cam_id = str(merged.get("cam_id", "")).strip()
        if not cam_id:
            LOG.error("Skipping stream without cam_id: %r", raw)
            continue
        if only and cam_id not in only:
            continue
        if only is None and not merged.get("enabled", True):
            LOG.info("[%s] disabled in config, skipping", cam_id)
            continue

        if merged.get("url"):
            url = os.path.expandvars(str(merged["url"]))
            unresolved = _ENV_PATTERN.findall(url)
            if unresolved:
                LOG.error(
                    "[%s] skipping: unset environment variable(s) %s in url",
                    cam_id, ", ".join(sorted(set(unresolved))),
                )
                continue
            merged["url"] = url

        kwargs = {k: v for k, v in merged.items() if k in _STREAM_KEYS}
        extra = {k: v for k, v in merged.items() if k not in _STREAM_KEYS}
        try:
            for key in ("output_size", "capture_size"):
                if key in kwargs:
                    kwargs[key] = _as_size(kwargs[key], key)
            configs.append(StreamConfig(**kwargs, extra=extra))
        except (TypeError, ValueError) as exc:
            LOG.error("[%s] invalid stream config, skipping: %s", cam_id, exc)

    if only:
        missing = set(only) - {c.cam_id for c in configs}
        if missing:
            LOG.warning("Requested stream(s) not loaded: %s", ", ".join(sorted(missing)))
    return configs


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FramePacket:
    """A decoded BGR frame. ``seq`` increases monotonically per stream."""

    cam_id: str
    frame: np.ndarray  # HxWx3 uint8 BGR, C-contiguous
    seq: int
    timestamp: float  # wall clock (epoch seconds) at arrival
    monotonic: float  # time.monotonic() at arrival, for latency maths


@dataclass(frozen=True)
class StreamStats:
    cam_id: str
    source: str
    connected: bool
    fps: float
    frames_received: int
    frames_dropped: int
    reconnect_count: int
    last_frame_ts: Optional[float]
    last_frame_age_s: Optional[float]
    resolution: Optional[tuple[int, int]]
    codec: Optional[str]
    last_error: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
class GstStreamReader(threading.Thread):
    """Background thread that keeps the latest hardware-decoded frame of one stream.

    Counters:
      * ``frames_received`` - frames delivered by the appsink.
      * ``frames_dropped``  - frames overwritten before any consumer read them
        (i.e. frames inference had to skip to stay real-time).
      * ``reconnect_count`` - pipeline teardown/rebuild cycles after a failure.
    """

    _BUS_POLL_NS = 200 * Gst.MSECOND
    _FPS_WINDOW_S = 2.0

    def __init__(self, config: StreamConfig) -> None:
        super().__init__(name=f"gst-{config.cam_id}", daemon=True)
        _ensure_gst_init()
        self.cfg = config
        self._stop_evt = threading.Event()
        self._cond = threading.Condition(threading.Lock())

        # State guarded by self._cond
        self._latest: Optional[FramePacket] = None
        self._latest_consumed = True
        self._seq = 0
        self._frames_received = 0
        self._frames_dropped = 0
        self._reconnect_count = 0
        self._last_frame_ts: Optional[float] = None
        self._last_frame_mono: Optional[float] = None
        self._arrivals: deque[float] = deque(maxlen=256)
        self._connected = False
        self._resolution: Optional[tuple[int, int]] = None
        self._codec: Optional[str] = None
        self._last_error: Optional[str] = None

        # Per-session state (only touched by this thread + GStreamer callbacks)
        self._pipeline: Optional[Gst.Pipeline] = None
        self._session = 0
        self._active_session = 0  # 0 while no pipeline is live; gates late callbacks
        self._session_frames = 0
        self._fatal_reason: Optional[str] = None
        # (element, handler_id) pairs, disconnected on teardown. Closures must never
        # capture the pipeline itself: a GClosure->pipeline ref is a cycle Python's
        # GC cannot see, which leaks the whole pipeline (incl. NVDEC buffers) per reconnect.
        self._handlers: list[tuple[Gst.Element, int]] = []
        self._caps_cache: Optional[Gst.Caps] = None
        self._layout: Optional[tuple[int, int, int]] = None  # (w, h, stride)

    # ---------------- public API ---------------- #
    def read(
        self, timeout: Optional[float] = None, newer_than: int = -1
    ) -> Optional[FramePacket]:
        """Return the latest frame.

        With ``newer_than`` set to the last ``seq`` you processed, blocks up to
        ``timeout`` seconds for a fresher frame and returns ``None`` if none
        arrives (``timeout=None`` returns immediately). Never returns a frame
        older than one already handed out.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._latest is None or self._latest.seq <= newer_than:
                if deadline is None or self._stop_evt.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            self._latest_consumed = True
            return self._latest

    def stats(self) -> StreamStats:
        now_mono = time.monotonic()
        with self._cond:
            recent = [t for t in self._arrivals if now_mono - t <= self._FPS_WINDOW_S]
            fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
            age = None if self._last_frame_mono is None else now_mono - self._last_frame_mono
            return StreamStats(
                cam_id=self.cfg.cam_id,
                source=self.cfg.display_source,
                connected=self._connected,
                fps=round(fps, 2),
                frames_received=self._frames_received,
                frames_dropped=self._frames_dropped,
                reconnect_count=self._reconnect_count,
                last_frame_ts=self._last_frame_ts,
                last_frame_age_s=None if age is None else round(age, 3),
                resolution=self._resolution,
                codec=self._codec,
                last_error=self._last_error,
            )

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
            if self.is_alive():
                LOG.warning("[%s] reader thread did not exit within %.1fs", self.cfg.cam_id, timeout)

    def pipeline_description(self) -> str:
        """Equivalent ``gst-launch-1.0`` string (for logs and manual debugging)."""
        tail = f"nvvidconv ! {self._output_caps_str()} ! appsink drop=true max-buffers=1 sync=false"
        if self.cfg.source == "usb":
            return f"{self._usb_head_str()} ! {tail}"
        enc = _CODEC_TO_ENCODING.get(self.cfg.codec, "H264")
        depay, parse = _RTP_CHAINS[enc]
        note = "  # depay/parse chosen from SDP at runtime" if self.cfg.codec == "auto" else ""
        return (
            f"rtspsrc location={self.cfg.display_source} protocols=tcp latency={self.cfg.latency_ms} "
            f"! {depay} ! {parse} ! nvv4l2decoder ! {tail}{note}"
        )

    # ---------------- thread main loop ---------------- #
    def run(self) -> None:
        cfg = self.cfg
        backoff = cfg.reconnect_backoff_s
        LOG.info("[%s] starting reader: %s", cfg.cam_id, self.pipeline_description())

        while not self._stop_evt.is_set():
            self._session += 1
            self._session_frames = 0
            self._fatal_reason = None
            reason = "unknown"
            try:
                self._pipeline = self._build_pipeline()
                self._active_session = self._session
                reason = self._run_session(self._pipeline)
            except Exception as exc:  # never let one stream kill its thread
                reason = f"exception: {exc!r}"
                LOG.exception("[%s] unexpected error in session %d", cfg.cam_id, self._session)
            finally:
                self._teardown()

            if self._stop_evt.is_set():
                break

            if self._session_frames > 0:
                backoff = cfg.reconnect_backoff_s  # healthy session -> reset backoff
            with self._cond:
                self._last_error = reason
                self._reconnect_count += 1
                n = self._reconnect_count
            LOG.warning(
                "[%s] stream lost (%s); reconnect #%d in %.1fs",
                cfg.cam_id, reason, n, backoff,
            )
            if self._stop_evt.wait(backoff):
                break
            backoff = min(backoff * 1.5, cfg.reconnect_backoff_max_s)

        LOG.info("[%s] reader stopped", cfg.cam_id)

    def _run_session(self, pipeline: Gst.Pipeline) -> str:
        cfg = self.cfg
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            return self._drain_bus_error(pipeline) or "failed to set pipeline to PLAYING"

        bus = pipeline.get_bus()
        start = time.monotonic()
        mask = Gst.MessageType.ERROR | Gst.MessageType.EOS | Gst.MessageType.WARNING

        while not self._stop_evt.is_set():
            msg = bus.timed_pop_filtered(self._BUS_POLL_NS, mask)
            if msg is not None:
                if msg.type == Gst.MessageType.EOS:
                    return "end-of-stream"
                if msg.type == Gst.MessageType.ERROR:
                    err, dbg = msg.parse_error()
                    LOG.debug("[%s] GStreamer error detail: %s", cfg.cam_id, dbg)
                    return f"{msg.src.get_name()}: {err.message}"
                if msg.type == Gst.MessageType.WARNING:
                    warn, _ = msg.parse_warning()
                    LOG.debug("[%s] GStreamer warning: %s", cfg.cam_id, warn.message)

            if self._fatal_reason:
                return self._fatal_reason
            now = time.monotonic()
            if self._session_frames == 0:
                if now - start > cfg.connect_timeout_s:
                    return f"no frame within connect timeout ({cfg.connect_timeout_s:.1f}s)"
            else:
                last = self._last_frame_mono or start
                if now - last > cfg.stall_timeout_s:
                    return f"stalled: no frame for {now - last:.1f}s"
        return "stopped"

    @staticmethod
    def _drain_bus_error(pipeline: Gst.Pipeline) -> Optional[str]:
        msg = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
        if msg is None:
            return None
        err, _ = msg.parse_error()
        return f"{msg.src.get_name()}: {err.message}"

    def _teardown(self) -> None:
        pipeline, self._pipeline = self._pipeline, None
        with self._cond:
            self._active_session = 0
            self._connected = False
        if pipeline is None:
            return
        pipeline.set_state(Gst.State.NULL)
        # Wait for the NULL transition so sockets/NVDEC/NvBuf surfaces are released
        # before the next session allocates new ones (prevents leaks on flapping cams).
        ret, _, _ = pipeline.get_state(3 * Gst.SECOND)
        if ret == Gst.StateChangeReturn.ASYNC:
            LOG.warning("[%s] pipeline slow to reach NULL state", self.cfg.cam_id)
        for element, handler_id in self._handlers:
            if element.handler_is_connected(handler_id):
                element.disconnect(handler_id)
        self._handlers.clear()
        bus = pipeline.get_bus()
        if bus is not None:
            bus.set_flushing(True)
        self._caps_cache = None
        self._layout = None

    # ---------------- pipeline construction ---------------- #
    def _output_caps_str(self) -> str:
        caps = "video/x-raw,format=BGRx"
        if self.cfg.output_size:
            w, h = self.cfg.output_size
            caps += f",width={w},height={h}"
        return caps

    def _usb_head_str(self) -> str:
        cfg = self.cfg
        fields = []
        if cfg.capture_size:
            fields += [f"width={cfg.capture_size[0]}", f"height={cfg.capture_size[1]}"]
        if cfg.capture_fps:
            fields.append(f"framerate={cfg.capture_fps}/1")
        extra = ("," + ",".join(fields)) if fields else ""
        if cfg.usb_format == "mjpeg":
            return f"v4l2src device={cfg.device} ! image/jpeg{extra} ! jpegparse ! nvv4l2decoder mjpeg=1"
        return f"v4l2src device={cfg.device} ! video/x-raw{extra}"

    @staticmethod
    def _make(factory: str, name: Optional[str] = None, **props: Any) -> Gst.Element:
        el = Gst.ElementFactory.make(factory, name)
        if el is None:
            raise RuntimeError(f"GStreamer element '{factory}' not available (JetPack multimedia installed?)")
        for key, value in props.items():
            el.set_property(key.replace("_", "-"), value)
        return el

    def _make_tail(self, pipeline: Gst.Pipeline) -> Gst.Element:
        """nvvidconv -> BGRx caps -> appsink. Returns nvvidconv (the tail's sink element)."""
        conv = self._make("nvvidconv", "conv")
        capsf = self._make("capsfilter", "outcaps", caps=Gst.Caps.from_string(self._output_caps_str()))
        sink = self._make(
            "appsink", "sink",
            emit_signals=True, drop=True, max_buffers=1, sync=False,
            enable_last_sample=False, qos=False,
        )
        session = self._session
        self._handlers.append((sink, sink.connect("new-sample", self._on_new_sample, session)))
        for el in (conv, capsf, sink):
            pipeline.add(el)
        if not (conv.link(capsf) and capsf.link(sink)):
            raise RuntimeError("failed to link nvvidconv ! capsfilter ! appsink")
        return conv

    def _build_pipeline(self) -> Gst.Pipeline:
        if self.cfg.source == "usb":
            desc = f"{self._usb_head_str()} ! nvvidconv name=conv ! {self._output_caps_str()} ! " \
                   "appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false " \
                   "enable-last-sample=false qos=false"
            pipeline = Gst.parse_launch(desc)
            sink = pipeline.get_by_name("sink")
            self._handlers.append((sink, sink.connect("new-sample", self._on_new_sample, self._session)))
            with self._cond:
                self._codec = f"v4l2/{self.cfg.usb_format}"
            return pipeline

        pipeline = Gst.Pipeline.new(f"pipe-{self.cfg.cam_id}-{self._session}")
        src = self._make("rtspsrc", "src", location=self.cfg.url, latency=self.cfg.latency_ms)
        Gst.util_set_object_arg(src, "protocols", "tcp")
        src.set_property("drop-on-latency", True)
        # Fail fast (µs) if the server/camera is unreachable rather than the 20 s default.
        src.set_property("tcp-timeout", int(self.cfg.connect_timeout_s * 1_000_000))

        decoder = self._make("nvv4l2decoder", "dec")
        if decoder.find_property("enable-max-performance") is not None:
            decoder.set_property("enable-max-performance", True)

        pipeline.add(src)
        pipeline.add(decoder)
        conv = self._make_tail(pipeline)
        if not decoder.link(conv):
            raise RuntimeError("failed to link nvv4l2decoder ! nvvidconv")

        self._handlers.append((src, src.connect("select-stream", self._on_select_stream)))
        self._handlers.append((src, src.connect("pad-added", self._on_pad_added)))
        return pipeline

    # ---------------- GStreamer callbacks (streaming threads) ---------------- #
    def _on_select_stream(self, _src: Gst.Element, _num: int, caps: Gst.Caps) -> bool:
        """Only SETUP video RTP streams (skip camera audio entirely)."""
        s = caps.get_structure(0)
        return s.get_string("media") == "video"

    def _on_pad_added(self, src: Gst.Element, pad: Gst.Pad) -> None:
        cam = self.cfg.cam_id
        pipeline = src.get_parent()
        decoder = pipeline.get_by_name("dec") if pipeline is not None else None
        if decoder is None:
            return
        caps = pad.get_current_caps() or pad.query_caps(None)
        s = caps.get_structure(0)
        if s.get_string("media") != "video":
            return
        if decoder.get_static_pad("sink").is_linked():
            LOG.debug("[%s] ignoring extra video pad %s", cam, pad.get_name())
            return

        encoding = (s.get_string("encoding-name") or "").upper()
        wanted = _CODEC_TO_ENCODING.get(self.cfg.codec)
        if wanted and encoding != wanted:
            LOG.warning("[%s] config says codec=%s but camera sends %s; using %s",
                        cam, self.cfg.codec, encoding, encoding)
        if encoding not in _RTP_CHAINS:
            self._fatal_reason = f"unsupported RTP encoding {encoding!r} (need H264/H265)"
            LOG.error("[%s] %s", cam, self._fatal_reason)
            return

        depay_name, parse_name = _RTP_CHAINS[encoding]
        depay = self._make(depay_name)
        parse = self._make(parse_name)
        pipeline.add(depay)
        pipeline.add(parse)
        if not (depay.link(parse) and parse.link(decoder)):
            LOG.error("[%s] failed to link %s ! %s ! nvv4l2decoder", cam, depay_name, parse_name)
            return
        depay.sync_state_with_parent()
        parse.sync_state_with_parent()
        ret = pad.link(depay.get_static_pad("sink"))
        if ret != Gst.PadLinkReturn.OK:
            LOG.error("[%s] failed to link rtspsrc pad: %s", cam, ret.value_nick)
            return
        with self._cond:
            self._codec = encoding
        LOG.info("[%s] negotiated %s -> %s ! %s ! nvv4l2decoder", cam, encoding, depay_name, parse_name)

    def _on_new_sample(self, sink: Gst.Element, session: int) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        if sample is None or session != self._active_session:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        caps = sample.get_caps()

        if self._layout is None or self._caps_cache is None or not caps.is_equal(self._caps_cache):
            st = caps.get_structure(0)
            ok_w, w = st.get_int("width")
            ok_h, h = st.get_int("height")
            if not (ok_w and ok_h):
                LOG.error("[%s] appsink caps without size: %s", self.cfg.cam_id, caps.to_string())
                return Gst.FlowReturn.ERROR
            stride = buf.get_size() // h
            self._caps_cache, self._layout = caps, (w, h, stride)
            LOG.info("[%s] receiving %dx%d BGRx (stride %d)", self.cfg.cam_id, w, h, stride)

        w, h, stride = self._layout
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            raw = np.frombuffer(info.data, dtype=np.uint8, count=h * stride)
            # Strided BGRx view -> single copy into a contiguous BGR array.
            frame = np.ascontiguousarray(raw.reshape(h, stride)[:, : w * 4].reshape(h, w, 4)[:, :, :3])
        except ValueError as exc:
            LOG.error("[%s] bad buffer layout: %s", self.cfg.cam_id, exc)
            self._layout = None
            return Gst.FlowReturn.OK
        finally:
            buf.unmap(info)

        now_mono, now_wall = time.monotonic(), time.time()
        with self._cond:
            if session != self._active_session:  # teardown raced us; discard
                return Gst.FlowReturn.OK
            if not self._latest_consumed:
                self._frames_dropped += 1
            self._seq += 1
            self._latest = FramePacket(self.cfg.cam_id, frame, self._seq, now_wall, now_mono)
            self._latest_consumed = False
            self._frames_received += 1
            self._last_frame_ts, self._last_frame_mono = now_wall, now_mono
            self._arrivals.append(now_mono)
            self._resolution = (w, h)
            if not self._connected:
                self._connected = True
                LOG.info("[%s] connected (session %d)", self.cfg.cam_id, session)
            self._cond.notify_all()
        self._session_frames += 1
        return Gst.FlowReturn.OK


# --------------------------------------------------------------------------- #
# Multi-stream manager
# --------------------------------------------------------------------------- #
class MultiStreamReader:
    """Owns one :class:`GstStreamReader` per configured camera."""

    def __init__(self, configs: list[StreamConfig]) -> None:
        ids = [c.cam_id for c in configs]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate cam_id(s): {sorted(dupes)}")
        self.readers: dict[str, GstStreamReader] = {c.cam_id: GstStreamReader(c) for c in configs}

    @classmethod
    def from_yaml(cls, path: str | Path, only: Optional[list[str]] = None) -> "MultiStreamReader":
        configs = load_stream_configs(path, only)
        if not configs:
            raise RuntimeError(f"no usable streams in {path}")
        return cls(configs)

    @property
    def cam_ids(self) -> list[str]:
        return list(self.readers)

    def start(self) -> "MultiStreamReader":
        for r in self.readers.values():
            r.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        for r in self.readers.values():
            r._stop_evt.set()
        for r in self.readers.values():
            r.stop(timeout)

    def read(self, cam_id: str, timeout: Optional[float] = None, newer_than: int = -1) -> Optional[FramePacket]:
        return self.readers[cam_id].read(timeout, newer_than)

    def stats(self) -> dict[str, StreamStats]:
        return {cid: r.stats() for cid, r in self.readers.items()}

    def __enter__(self) -> "MultiStreamReader":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# CLI: ingestion smoke test
# --------------------------------------------------------------------------- #
def _format_table(stats: dict[str, StreamStats]) -> str:
    hdr = f"{'cam':<8}{'up':<4}{'fps':>7}{'recv':>8}{'drop':>7}{'reconn':>8}{'age(s)':>8}  {'res':<11}{'codec':<8}last_error"
    lines = [hdr, "-" * len(hdr)]
    for s in stats.values():
        res = f"{s.resolution[0]}x{s.resolution[1]}" if s.resolution else "-"
        age = f"{s.last_frame_age_s:.2f}" if s.last_frame_age_s is not None else "-"
        lines.append(
            f"{s.cam_id:<8}{('Y' if s.connected else 'n'):<4}{s.fps:>7.1f}{s.frames_received:>8}"
            f"{s.frames_dropped:>7}{s.reconnect_count:>8}{age:>8}  {res:<11}{(s.codec or '-'):<8}"
            f"{(s.last_error or '')[:60]}"
        )
    return "\n".join(lines)


def _save_snapshots(msr: MultiStreamReader, out_dir: Path) -> None:
    try:
        import cv2  # only for JPEG encoding; capture never uses cv2
    except ImportError:
        LOG.warning("cv2 not importable; skipping snapshots")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in msr.cam_ids:
        pkt = msr.read(cid)
        if pkt is None:
            LOG.warning("[%s] no frame to snapshot", cid)
            continue
        path = out_dir / f"{cid}.jpg"
        cv2.imwrite(str(path), pkt.frame)
        LOG.info("[%s] snapshot -> %s", cid, path)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hardware-decoded multi-stream ingest smoke test")
    ap.add_argument("--config", default="config/streams.yaml")
    ap.add_argument("--streams", nargs="*", help="cam_ids to run (default: all enabled)")
    ap.add_argument("--duration", type=float, default=0, help="seconds to run (0 = until Ctrl-C)")
    ap.add_argument("--interval", type=float, default=2.0, help="stats print interval (s)")
    ap.add_argument("--snapshot-dir", type=Path, help="save one JPEG per stream on exit")
    ap.add_argument("--print-pipelines", action="store_true", help="print gst-launch equivalents and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(threadName)-10s %(message)s",
    )
    msr = MultiStreamReader.from_yaml(args.config, args.streams or None)

    if args.print_pipelines:
        for r in msr.readers.values():
            print(f"{r.cfg.cam_id}: gst-launch-1.0 {r.pipeline_description()}")
        return 0

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    t_end = time.monotonic() + args.duration if args.duration > 0 else float("inf")
    next_print = time.monotonic() + args.interval
    with msr:
        while not stop.is_set():
            now = time.monotonic()
            if now >= t_end:
                break
            if now >= next_print:
                print(_format_table(msr.stats()) + "\n", flush=True)
                next_print = now + args.interval
            stop.wait(min(next_print, t_end) - now)
        if args.snapshot_dir:
            _save_snapshots(msr, args.snapshot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
