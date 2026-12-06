"""Resilience tests: RTSP source restarts mid-stream (needs Jetson + running MediaMTX).

Run:  python3 -m pytest -v tests/test_reconnect.py
These are integration tests: they skip (not fail) when Docker, the MediaMTX
container, the RTSP stream or GStreamer/NVDEC are unavailable.
"""

from __future__ import annotations

import gc
import os
import shutil
import socket
import subprocess
import time
from typing import Callable

import psutil
import pytest

pytestmark = pytest.mark.integration

CONTAINER = os.getenv("MEDIAMTX_CONTAINER", "mediamtx")
RTSP_HOST, RTSP_PORT = "localhost", 8554
CAM1 = f"rtsp://{RTSP_HOST}:{RTSP_PORT}/cam1"
RECOVERY_BUDGET_S = 8.0  # spec: reconnected and flowing again within 8 s
RSS_BUDGET_MB = 100.0  # spec: RSS growth across the outage < 100 MB


# --------------------------------------------------------------------------- #
# Environment guards
# --------------------------------------------------------------------------- #
def _container_running() -> bool:
    if shutil.which("docker") is None:
        return False
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == "true"


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module", autouse=True)
def require_stack() -> None:
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        if Gst.ElementFactory.find("nvv4l2decoder") is None:
            pytest.skip("nvv4l2decoder not available (not a Jetson?)")
    except (ImportError, ValueError) as exc:
        pytest.skip(f"GStreamer/PyGObject unavailable: {exc}")
    if not _container_running():
        pytest.skip(f"docker container '{CONTAINER}' not running (docker compose up -d)")
    if not _port_open(RTSP_HOST, RTSP_PORT):
        pytest.skip(f"RTSP port {RTSP_PORT} not reachable")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _wait_for(pred: Callable[[], bool], timeout: float, interval: float = 0.05) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(interval)
    return pred()


def _rss_mb() -> float:
    gc.collect()
    return psutil.Process().memory_info().rss / 2**20


def _restart_mediamtx() -> float:
    """Abrupt drop (SIGKILL, no grace period) like a camera power cut. Returns monotonic start."""
    t0 = time.monotonic()
    subprocess.run(["docker", "restart", "-t", "0", CONTAINER], check=True, capture_output=True, timeout=30)
    return t0


def _reader(url: str = CAM1, cam_id: str = "cam1"):
    from src.gst_reader import GstStreamReader, StreamConfig

    return GstStreamReader(StreamConfig(cam_id=cam_id, url=url, output_size=(1280, 720)))


def _assert_recovers(reader, frames_before: int, reconnects_before: int, t0: float) -> float:
    """Reconnected AND >= 15 new frames within the budget; returns recovery time (s)."""
    ok = _wait_for(
        lambda: (s := reader.stats()).reconnect_count > reconnects_before
        and s.connected and s.frames_received >= frames_before + 15,
        timeout=RECOVERY_BUDGET_S - (time.monotonic() - t0),
    )
    s = reader.stats()
    assert ok, (f"not recovered within {RECOVERY_BUDGET_S:.0f}s: reconnects={s.reconnect_count} "
                f"connected={s.connected} frames={s.frames_received} (before {frames_before}) "
                f"last_error={s.last_error!r}")
    return time.monotonic() - t0


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_recovers_from_mediamtx_restart() -> None:
    """Spec 4.7: frames flowing -> docker restart -> reconnected + flowing within 8 s, RSS delta < 100 MB."""
    reader = _reader()
    reader.start()
    try:
        assert _wait_for(lambda: reader.stats().frames_received > 30, timeout=15), \
            f"stream never started: {reader.stats()}"
        rss_before = _rss_mb()
        before = reader.stats()

        t0 = _restart_mediamtx()
        recovery_s = _assert_recovers(reader, before.frames_received, before.reconnect_count, t0)

        after = reader.stats()
        assert after.reconnect_count >= 1
        # frames keep incrementing after recovery (not a single stale frame)
        n = after.frames_received
        assert _wait_for(lambda: reader.stats().frames_received > n + 15, timeout=2.0)
        rss_delta = _rss_mb() - rss_before
        print(f"\nrecovered in {recovery_s:.2f}s, RSS delta {rss_delta:+.1f} MB, last_error={after.last_error!r}")
        assert rss_delta < RSS_BUDGET_MB
    finally:
        reader.stop()
    assert not reader.is_alive(), "reader thread did not shut down"


def test_repeated_restarts_do_not_leak() -> None:
    """3 consecutive outages: every one recovers in budget and RSS stays bounded (leak check)."""
    reader = _reader()
    reader.start()
    try:
        assert _wait_for(lambda: reader.stats().frames_received > 30, timeout=15)
        # first reconnect warms up decoder/allocator pools; measure growth after it.
        # Snapshot stats BEFORE the restart: the reader sees the EOS while `docker restart`
        # is still returning, so a snapshot taken after it may already include the reconnect.
        s = reader.stats()
        t0 = _restart_mediamtx()
        _assert_recovers(reader, s.frames_received, s.reconnect_count, t0)
        rss_base = _rss_mb()
        times = []
        for _ in range(3):
            s = reader.stats()
            t0 = _restart_mediamtx()
            times.append(_assert_recovers(reader, s.frames_received, s.reconnect_count, t0))
            time.sleep(1.0)
        growth = _rss_mb() - rss_base
        print(f"\nrecovery times {[round(t, 2) for t in times]} s, RSS growth over 3 cycles {growth:+.1f} MB")
        assert growth < RSS_BUDGET_MB
        assert reader.stats().reconnect_count >= 4
    finally:
        reader.stop()


def test_dead_stream_does_not_affect_healthy_stream() -> None:
    """A camera that never connects keeps retrying with backoff; the healthy stream is unaffected."""
    from src.gst_reader import MultiStreamReader, StreamConfig

    msr = MultiStreamReader([
        StreamConfig(cam_id="good", url=CAM1, output_size=(1280, 720)),
        StreamConfig(cam_id="dead", url=f"rtsp://{RTSP_HOST}:{RTSP_PORT}/does_not_exist",
                     output_size=(1280, 720)),
    ]).start()
    try:
        assert _wait_for(lambda: msr.stats()["good"].frames_received > 30, timeout=15)
        start = msr.stats()["good"].frames_received
        time.sleep(6.0)
        good, dead = msr.stats()["good"], msr.stats()["dead"]
        fps = (good.frames_received - start) / 6.0
        print(f"\nhealthy stream {fps:.1f} FPS while dead stream retried {dead.reconnect_count}x "
              f"({dead.last_error!r})")
        assert fps > 25.0, "healthy stream slowed down by the failing one"
        assert good.reconnect_count == 0
        assert dead.frames_received == 0 and dead.reconnect_count >= 2 and not dead.connected
    finally:
        msr.stop()
