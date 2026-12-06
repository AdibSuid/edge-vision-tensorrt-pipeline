"""Unit tests for the zone-intrusion deduplication state machine (CPU only, no streams)."""

from __future__ import annotations

import numpy as np
import pytest

from src.tracker_zones import ZoneConfig, ZoneIntrusionDetector, iso_utc, zones_from_config

# Square zone in the middle of the frame.
LANE = ZoneConfig("lane", ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)), frozenset({"person"}), cooldown_s=30.0)
IN, OUT, EDGE_OUT = (0.5, 0.5), (0.1, 0.1), (0.61, 0.5)


def step(det: ZoneIntrusionDetector, t: float, *tracks: tuple[int, tuple[float, float]], cls: str = "person"):
    ids = [tid for tid, _ in tracks]
    anchors = np.array([pt for _, pt in tracks], dtype=float).reshape(len(tracks), 2)
    return det.update(ids, [cls] * len(ids), [0.9] * len(ids), anchors, timestamp=t)


def make(**kw) -> ZoneIntrusionDetector:
    return ZoneIntrusionDetector("cam1", [LANE], enter_frames=kw.pop("enter", 2), exit_frames=kw.pop("exit", 5), **kw)


def run(det, frames, start=0.0, fps=30.0):
    """frames: list of (tid, point) tuples per frame; returns all events."""
    events = []
    for i, tracks in enumerate(frames):
        events += step(det, start + i / fps, *tracks)
    return events


def test_single_alert_for_long_stay():
    det = make()
    events = run(det, [[(7, IN)]] * 300)  # 10 s inside
    assert len(events) == 1
    e = events[0]
    assert (e.cam_id, e.zone_name, e.tracker_id, e.class_name) == ("cam1", "lane", 7, "person")


def test_entry_requires_enter_frames():
    det = make(enter=3)
    assert run(det, [[(1, IN)], [(1, IN)]]) == []
    assert len(step(det, 0.1, (1, IN))) == 1


def test_one_frame_blip_never_alerts():
    det = make(enter=2)
    assert run(det, [[(1, IN)], [(1, OUT)], [(1, IN)], [(1, OUT)]]) == []


def test_jitter_on_edge_does_not_realert():
    lane0 =ZoneConfig("lane", LANE.polygon, LANE.classes, cooldown_s=0.0)  # no cooldown: hysteresis alone
    det = ZoneIntrusionDetector("cam1", [lane0], enter_frames=2, exit_frames=5)
    jitter = [[(3, IN)], [(3, IN)]] + [[(3, EDGE_OUT)], [(3, IN)], [(3, IN)]] * 20
    assert len(run(det, jitter)) == 1


def test_reentry_within_cooldown_suppressed_then_allowed_after():
    det = make()
    stay, leave = [[(5, IN)]] * 10, [[(5, OUT)]] * 10
    assert len(run(det, stay + leave, start=0.0)) == 1
    assert run(det, stay + leave, start=5.0) == []  # back after 5 s: within 30 s cooldown
    assert det.events_suppressed == 1
    assert len(run(det, stay, start=40.0)) == 1  # after cooldown: new alert


def test_distinct_tracks_alert_independently():
    det = make()
    events = run(det, [[(1, IN), (2, IN), (3, OUT)]] * 5)
    assert sorted(e.tracker_id for e in events) == [1, 2]


def test_class_filter():
    det = make()
    events = []
    for i in range(10):
        events += step(det, i / 30, (9, IN), cls="truck")
    assert events == []


def test_track_first_seen_inside_counts_as_entry():
    det = make()
    assert len(run(det, [[(4, IN)]] * 3)) == 1


def test_state_is_bounded_and_purged():
    det = make(track_ttl_s=1.0)
    # 500 short-lived tracks pass through the zone
    for k in range(500):
        run(det, [[(k, IN)]] * 3 + [[(k, OUT)]] * 6, start=k * 0.5)
    run(det, [[]], start=500 * 0.5 + 60.0)  # long after: everything expired
    assert det.state_size == 0


def test_occupancy_reports_confirmed_tracks():
    det = make()
    run(det, [[(1, IN), (2, OUT)]] * 3)
    assert det.occupancy() == {"lane": [1]}


def test_occupancy_excludes_lost_tracks():
    det = make(track_ttl_s=10.0)
    run(det, [[(1, IN)]] * 3)  # track 1 confirmed inside, then lost (e.g. looped clip / occlusion)
    run(det, [[(2, IN)]] * 3, start=1.0)  # 1 s later only track 2 is visible
    assert det.occupancy() == {"lane": [2]}
    assert len(step(det, 1.2, (1, IN))) == 0  # track 1 reappears within TTL: still inside, no re-alert


def test_event_payload_shape():
    det = make()
    e = run(det, [[(11, IN)]] * 2, start=1_796_640_930.0)[0].to_dict()
    assert set(e) == {"event_id", "timestamp", "cam_id", "zone_name", "tracker_id", "class_name", "confidence"}
    assert e["timestamp"].endswith("Z") and "T" in e["timestamp"]
    assert isinstance(e["tracker_id"], int) and 0 <= e["confidence"] <= 1


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        make().update([1, 2], ["person"], [0.9], np.zeros((2, 2)))


def test_zones_from_config_and_validation():
    zones = zones_from_config([{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "classes": ["person"]}], 12.0)
    assert zones[0].cooldown_s == 12.0 and zones[0].allows("person") and not zones[0].allows("car")
    with pytest.raises(ValueError):
        zones_from_config([{"name": "b", "polygon": [[0, 0], [2, 0], [1, 1]]}], 1.0)  # out of 0-1 range
    with pytest.raises(ValueError):
        zones_from_config([{"name": "c", "polygon": [[0, 0], [1, 0], [1, 1]]}] * 2, 1.0)  # duplicate


def test_iso_utc():
    assert iso_utc(0.0) == "1970-01-01T00:00:00.000Z"
