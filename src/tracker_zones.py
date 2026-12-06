"""ByteTrack wrapper + polygon zone intrusion state machine.

Two layers:

* :class:`ZoneIntrusionDetector` - pure NumPy state machine (no GPU, no
  supervision) that turns per-frame tracked detections into **deduplicated**
  zone-entry events. Unit-tested in ``tests/test_tracker_zones.py``.
* :class:`CameraAnalytics` - one per camera: ``supervision`` ByteTrack for
  persistent ``tracker_id`` s, then the detector above.

Deduplication rules (per ``(tracker_id, zone)``)::

    OUTSIDE --[inside for enter_frames consecutive frames]--> INSIDE   (alert, unless in cooldown)
    INSIDE  --[outside for exit_frames consecutive frames]--> OUTSIDE  (no alert)

* An alert fires on the OUTSIDE->INSIDE transition only, never per frame.
* ``exit_frames`` hysteresis stops box jitter on a zone edge from re-arming the alert.
* A re-entry by the same tracker_id within ``cooldown_s`` of its last alert is
  suppressed (person stepping in and out of a lane).
* A track first seen already inside a zone counts as an entry (intrusion
  started while it was untracked/occluded).
* State for tracks unseen for ``track_ttl_s`` is purged, so memory stays bounded.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from matplotlib.path import Path as MplPath

LOG = logging.getLogger(__name__)


def iso_utc(ts: float) -> str:
    """Epoch seconds -> ISO-8601 UTC with millisecond precision, e.g. 2026-12-07T10:15:30.123Z."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# Config / events
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ZoneConfig:
    name: str
    polygon: tuple[tuple[float, float], ...]  # normalised [0,1] (x, y), origin top-left
    classes: frozenset[str] = frozenset()  # empty = every class
    cooldown_s: float = 30.0

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(f"zone {self.name!r}: polygon needs >= 3 points")
        pts = np.asarray(self.polygon, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or (pts < 0).any() or (pts > 1).any():
            raise ValueError(f"zone {self.name!r}: polygon must be [[x, y], ...] in normalised 0-1 coords")
        if self.cooldown_s < 0:
            raise ValueError(f"zone {self.name!r}: cooldown_s must be >= 0")

    def allows(self, class_name: str) -> bool:
        return not self.classes or class_name in self.classes


def zones_from_config(raw_zones: Optional[Iterable[dict[str, Any]]], default_cooldown_s: float) -> list[ZoneConfig]:
    zones = []
    for z in raw_zones or []:
        zones.append(ZoneConfig(
            name=str(z["name"]),
            polygon=tuple((float(x), float(y)) for x, y in z["polygon"]),
            classes=frozenset(z.get("classes") or ()),
            cooldown_s=float(z.get("cooldown_s", default_cooldown_s)),
        ))
    names = [z.name for z in zones]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate zone names: {names}")
    return zones


@dataclass(frozen=True)
class ZoneEvent:
    event_id: str
    timestamp: str
    cam_id: str
    zone_name: str
    tracker_id: int
    class_name: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _ZoneTrackState:
    inside: bool = False
    in_count: int = 0
    out_count: int = 0


# --------------------------------------------------------------------------- #
# Pure state machine
# --------------------------------------------------------------------------- #
class ZoneIntrusionDetector:
    """Turns tracked detections into once-per-entry zone events for one camera."""

    def __init__(
        self,
        cam_id: str,
        zones: Sequence[ZoneConfig],
        enter_frames: int = 2,
        exit_frames: int = 5,
        track_ttl_s: float = 10.0,
    ) -> None:
        if enter_frames < 1 or exit_frames < 1:
            raise ValueError("enter_frames and exit_frames must be >= 1")
        self.cam_id = cam_id
        self.zones = list(zones)
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.track_ttl_s = track_ttl_s
        self._paths = [MplPath(np.asarray(z.polygon, dtype=float)) for z in self.zones]
        self._state: dict[tuple[int, str], _ZoneTrackState] = {}
        self._last_alert: dict[tuple[int, str], float] = {}
        self._last_seen: dict[int, float] = {}
        self._last_ts: Optional[float] = None
        self.events_emitted = 0
        self.events_suppressed = 0

    def update(
        self,
        tracker_ids: Sequence[int] | np.ndarray,
        class_names: Sequence[str],
        confidences: Sequence[float] | np.ndarray,
        anchors_norm: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> list[ZoneEvent]:
        """Advance one frame. ``anchors_norm``: (N, 2) bottom-centre points in 0-1 coords."""
        ts = time.time() if timestamp is None else timestamp
        self._last_ts = ts
        n = len(tracker_ids)
        if not (len(class_names) == len(confidences) == n and np.shape(anchors_norm)[:1] == (n,)):
            raise ValueError("tracker_ids, class_names, confidences and anchors must have equal length")
        events: list[ZoneEvent] = []
        if n:
            anchors = np.asarray(anchors_norm, dtype=float).reshape(n, 2)
            inside = np.stack([p.contains_points(anchors) for p in self._paths], axis=1) if self._paths \
                else np.zeros((n, 0), dtype=bool)
            for i in range(n):
                tid = int(tracker_ids[i])
                self._last_seen[tid] = ts
                for zi, zone in enumerate(self.zones):
                    if not zone.allows(class_names[i]):
                        continue
                    ev = self._step((tid, zone.name), bool(inside[i, zi]), zone, tid,
                                    class_names[i], float(confidences[i]), ts)
                    if ev is not None:
                        events.append(ev)
        self._purge(ts)
        return events

    def _step(self, key: tuple[int, str], inside_now: bool, zone: ZoneConfig, tid: int,
              class_name: str, conf: float, ts: float) -> Optional[ZoneEvent]:
        st = self._state.get(key)
        if st is None:
            if not inside_now:
                return None  # don't keep state for every track outside every zone
            st = self._state[key] = _ZoneTrackState()
        if inside_now:
            st.in_count += 1
            st.out_count = 0
            if not st.inside and st.in_count >= self.enter_frames:
                st.inside = True
                last = self._last_alert.get(key)
                if last is not None and ts - last < zone.cooldown_s:
                    self.events_suppressed += 1
                    LOG.debug("[%s] re-entry of #%d into %s suppressed (cooldown)", self.cam_id, tid, zone.name)
                    return None
                self._last_alert[key] = ts
                self.events_emitted += 1
                return ZoneEvent(str(uuid.uuid4()), iso_utc(ts), self.cam_id, zone.name, tid,
                                 class_name, round(conf, 3))
        else:
            st.out_count += 1
            st.in_count = 0
            if st.inside and st.out_count >= self.exit_frames:
                st.inside = False
            if not st.inside and st.out_count >= self.exit_frames:
                del self._state[key]  # fully outside: drop state, keep cooldown timestamp only
        return None

    def _purge(self, ts: float) -> None:
        gone = [t for t, seen in self._last_seen.items() if ts - seen > self.track_ttl_s]
        if gone:
            gone_set = set(gone)
            for t in gone:
                del self._last_seen[t]
            for k in [k for k in self._state if k[0] in gone_set]:
                del self._state[k]
        cooldowns = {z.name: z.cooldown_s for z in self.zones}
        for k in [k for k, t in self._last_alert.items()
                  if ts - t > cooldowns.get(k[1], 0) and k[0] not in self._last_seen]:
            del self._last_alert[k]

    def occupancy(self, max_unseen_s: float = 0.5) -> dict[str, list[int]]:
        """Zone name -> tracker_ids confirmed inside AND seen within ``max_unseen_s``.

        Lost tracks keep their state until ``track_ttl_s`` (so a briefly occluded
        person does not re-alert), but must not count as present occupancy.
        """
        occ: dict[str, list[int]] = {z.name: [] for z in self.zones}
        if self._last_ts is None:
            return occ
        for (tid, zname), st in self._state.items():
            if st.inside and self._last_ts - self._last_seen.get(tid, -1e18) <= max_unseen_s:
                occ[zname].append(tid)
        return occ

    @property
    def state_size(self) -> int:
        return len(self._state) + len(self._last_alert) + len(self._last_seen)


# --------------------------------------------------------------------------- #
# Per-camera tracking + zones
# --------------------------------------------------------------------------- #
@dataclass
class TrackerSettings:
    track_activation_threshold: float = 0.35
    lost_track_buffer: int = 30
    minimum_matching_threshold: float = 0.8
    frame_rate: float = 30.0
    extra: dict[str, Any] = field(default_factory=dict)


class CameraAnalytics:
    """ByteTrack (one instance per stream) + zone intrusion detection for one camera."""

    def __init__(
        self,
        cam_id: str,
        zones: Sequence[ZoneConfig],
        tracker: Optional[TrackerSettings] = None,
        enter_frames: int = 2,
        exit_frames: int = 5,
    ) -> None:
        # Imported from the module directly: supervision 0.28-0.30 wraps the public
        # `sv.ByteTrack` in a deprecation proxy (it moved to the `trackers` package
        # and was removed in 0.31; we pin supervision==0.30.9).
        import supervision as sv
        from supervision.tracker.byte_tracker.core import ByteTrack

        self._sv = sv
        t = tracker or TrackerSettings()
        self.cam_id = cam_id
        self.tracker = ByteTrack(
            track_activation_threshold=t.track_activation_threshold,
            lost_track_buffer=t.lost_track_buffer,
            minimum_matching_threshold=t.minimum_matching_threshold,
            frame_rate=t.frame_rate,
        )
        self.zones = ZoneIntrusionDetector(cam_id, zones, enter_frames, exit_frames)

    def process(self, xyxy: np.ndarray, confidence: np.ndarray, class_id: np.ndarray,
                frame_size: tuple[int, int], names: dict[int, str], timestamp: float) -> tuple[Any, list[ZoneEvent]]:
        """Raw detections for one frame -> (tracked ``sv.Detections``, new zone events).

        Building ``sv.Detections`` from arrays (instead of ``from_ultralytics``)
        avoids materialising Ultralytics ``Results`` objects per frame.
        """
        sv = self._sv
        dets = self.tracker.update_with_detections(
            sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id))
        if len(dets) == 0:
            return dets, self.zones.update([], [], [], np.zeros((0, 2)), timestamp)
        w, h = frame_size
        anchors = dets.get_anchors_coordinates(sv.Position.BOTTOM_CENTER) / np.array([w, h], dtype=float)
        # Feet exactly on the bottom edge (y == 1.0) must still count as inside.
        anchors = np.clip(anchors, 0.0, 1.0 - 1e-6)
        labels = [names[int(c)] for c in dets.class_id]
        events = self.zones.update(dets.tracker_id, labels, dets.confidence, anchors, timestamp)
        return dets, events

    def reset(self) -> None:
        """Forget tracks (e.g. after a long stream outage: ids would not match anyway)."""
        self.tracker.reset()
