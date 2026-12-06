"""FastAPI receiver: MQTT ``vision/#`` -> SQLite, plus REST endpoints.

* ``vision/alerts/{cam_id}`` -> ``alerts`` table. ``event_id`` is the primary key
  and inserts are ``INSERT OR IGNORE``: MQTT QoS 1 is at-least-once, so a
  redelivered alert is stored exactly once.
* ``vision/health`` -> ``health`` table (pruned after ``HEALTH_RETENTION_DAYS``)
  and the in-memory "latest" snapshot.
* ``vision/status`` -> pipeline ``online`` / ``offline`` (retained + Last Will).

Endpoints::

    GET /health                  latest pipeline health, stream statuses, staleness, API status
    GET /alerts?limit=50         newest-first deduplicated zone alerts (filters: cam_id, zone_name, since)
    GET /alerts/summary          alert counts per camera/zone

Run::

    uvicorn src.api:app --host 0.0.0.0 --port 8000

Configuration (env): ``MQTT_HOST`` (localhost), ``MQTT_PORT`` (1883),
``MQTT_TOPIC_PREFIX`` (vision), ``TELEMETRY_DB`` (data/telemetry.db),
``HEALTH_RETENTION_DAYS`` (7), ``HEALTH_STALE_S`` (15).

Deliberately self-contained (no torch / GStreamer imports) so it runs in a
slim container next to the GPU pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import paho.mqtt.client as mqtt
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, ValidationError

LOG = logging.getLogger("api")

MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
PREFIX = os.getenv("MQTT_TOPIC_PREFIX", "vision").rstrip("/")
DB_PATH = Path(os.getenv("TELEMETRY_DB", Path(__file__).resolve().parents[1] / "data" / "telemetry.db"))
RETENTION_DAYS = float(os.getenv("HEALTH_RETENTION_DAYS", "7"))
STALE_S = float(os.getenv("HEALTH_STALE_S", "15"))


# --------------------------------------------------------------------------- #
# Message schemas
# --------------------------------------------------------------------------- #
class AlertEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    event_id: str = Field(min_length=8, max_length=64)
    timestamp: str
    cam_id: str = Field(min_length=1, max_length=64)
    zone_name: str = Field(min_length=1, max_length=128)
    tracker_id: int
    class_name: str = Field(max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)


class HealthSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")  # stream statuses etc. are kept verbatim
    timestamp: str
    total_fps: float
    inference_p99_ms: Optional[float] = None
    active_streams: int
    reconnect_count: int
    rss_memory_mb: float


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    event_id    TEXT PRIMARY KEY,
    ts          TEXT NOT NULL,
    cam_id      TEXT NOT NULL,
    zone_name   TEXT NOT NULL,
    tracker_id  INTEGER NOT NULL,
    class_name  TEXT NOT NULL,
    confidence  REAL NOT NULL,
    received_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts (ts DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_cam_ts ON alerts (cam_id, ts DESC);
CREATE TABLE IF NOT EXISTS health (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    received_at TEXT NOT NULL,
    payload     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_health_ts ON health (ts DESC);
"""


class TelemetryStore:
    """SQLite (WAL) shared by the MQTT thread (writes) and request handlers (reads)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        self._health_inserts = 0

    def add_alert(self, ev: AlertEvent) -> bool:
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?,?,?)",
                (ev.event_id, ev.timestamp, ev.cam_id, ev.zone_name, ev.tracker_id, ev.class_name,
                 ev.confidence, _utc_now()),
            )
            return cur.rowcount == 1

    def add_health(self, snap: HealthSnapshot, raw: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT INTO health (ts, received_at, payload) VALUES (?,?,?)",
                             (snap.timestamp, _utc_now(), json.dumps(raw)))
            self._health_inserts += 1
            if self._health_inserts % 500 == 1:
                cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat(
                    timespec="milliseconds").replace("+00:00", "Z")  # same format as received_at
                self._db.execute("DELETE FROM health WHERE received_at < ?", (cutoff,))

    def latest_health(self) -> Optional[tuple[dict[str, Any], str]]:
        with self._lock:
            row = self._db.execute("SELECT payload, received_at FROM health ORDER BY id DESC LIMIT 1").fetchone()
        return (json.loads(row["payload"]), row["received_at"]) if row else None

    def alerts(self, limit: int, cam_id: Optional[str], zone_name: Optional[str],
               since: Optional[str]) -> list[dict[str, Any]]:
        # Same field names as the MQTT alert payload (column `ts` -> `timestamp`).
        q = ("SELECT event_id, ts AS timestamp, cam_id, zone_name, tracker_id, class_name, confidence, "
             "received_at FROM alerts WHERE 1=1")
        args: list[Any] = []
        if cam_id:
            q += " AND cam_id = ?"
            args.append(cam_id)
        if zone_name:
            q += " AND zone_name = ?"
            args.append(zone_name)
        if since:
            q += " AND ts >= ?"
            args.append(since)
        q += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return [dict(r) for r in self._db.execute(q, args).fetchall()]

    def summary(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT cam_id, zone_name, COUNT(*) AS alerts, MAX(ts) AS last_alert "
                "FROM alerts GROUP BY cam_id, zone_name ORDER BY cam_id, zone_name").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --------------------------------------------------------------------------- #
# MQTT ingest
# --------------------------------------------------------------------------- #
class MqttIngest:
    def __init__(self, store: TelemetryStore, host: str, port: int, prefix: str) -> None:
        self.store, self.host, self.port, self.prefix = store, host, port, prefix
        self.connected = False
        self.pipeline_status = "unknown"
        self.latest_health: Optional[dict[str, Any]] = None
        self.counters = {"alerts_stored": 0, "alerts_duplicate": 0, "health_stored": 0, "invalid": 0}
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"edge-vision-api-{os.getpid()}")
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self) -> None:
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.disconnect()
        self.client.loop_stop()

    def _on_connect(self, client, _u, _f, reason_code, _p) -> None:  # noqa: ANN001
        if reason_code.is_failure:
            LOG.error("MQTT connect refused: %s", reason_code)
            return
        self.connected = True
        client.subscribe(f"{self.prefix}/#", qos=1)
        LOG.info("subscribed to %s/# on %s:%d", self.prefix, self.host, self.port)

    def _on_disconnect(self, _c, _u, _f, reason_code, _p) -> None:  # noqa: ANN001
        self.connected = False
        LOG.warning("MQTT disconnected (%s); auto-reconnecting", reason_code)

    def _on_message(self, _c, _u, msg) -> None:  # noqa: ANN001
        topic = msg.topic
        try:
            if topic == f"{self.prefix}/status":
                self.pipeline_status = msg.payload.decode(errors="replace")[:16]
                return
            data = json.loads(msg.payload)
            if topic.startswith(f"{self.prefix}/alerts/"):
                ev = AlertEvent.model_validate(data)
                topic_cam = topic.rsplit("/", 1)[-1]
                if topic_cam != ev.cam_id:
                    LOG.warning("alert on %s carries cam_id=%s", topic, ev.cam_id)
                if self.store.add_alert(ev):
                    self.counters["alerts_stored"] += 1
                else:
                    self.counters["alerts_duplicate"] += 1
            elif topic == f"{self.prefix}/health":
                snap = HealthSnapshot.model_validate(data)
                self.store.add_health(snap, data)
                self.latest_health = data
                self.counters["health_stored"] += 1
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            self.counters["invalid"] += 1
            LOG.warning("dropping invalid message on %s: %s", topic, str(exc)[:200])
        except sqlite3.Error:
            LOG.exception("database error on %s", topic)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    store = TelemetryStore(DB_PATH)
    ingest = MqttIngest(store, MQTT_HOST, MQTT_PORT, PREFIX)
    ingest.start()
    app.state.store, app.state.ingest = store, ingest
    LOG.info("telemetry db: %s", DB_PATH)
    try:
        yield
    finally:
        ingest.stop()
        store.close()


app = FastAPI(title="Edge Vision Telemetry API", version="0.3.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    ingest: MqttIngest = app.state.ingest
    payload = ingest.latest_health
    if payload is None and (row := app.state.store.latest_health()) is not None:  # fresh API: use DB
        payload = row[0]
    # Age from the snapshot's own timestamp, not receipt time: a *retained* health message from a
    # pipeline that died long ago is delivered instantly on subscribe and must still read as stale.
    age = None
    if payload is not None:
        try:
            ts = datetime.fromisoformat(str(payload.get("timestamp", "")).replace("Z", "+00:00"))
            age = round((datetime.now(timezone.utc) - ts).total_seconds(), 1)
        except ValueError:
            pass
    return {
        "pipeline_status": ingest.pipeline_status,
        "stale": age is None or age > STALE_S,
        "last_update_age_s": age,
        "pipeline": payload,
        "api": {"mqtt_connected": ingest.connected, "broker": f"{MQTT_HOST}:{MQTT_PORT}", **ingest.counters},
    }


@app.get("/alerts")
def alerts(
    limit: int = Query(50, ge=1, le=1000),
    cam_id: Optional[str] = Query(None, max_length=64),
    zone_name: Optional[str] = Query(None, max_length=128),
    since: Optional[str] = Query(None, description="ISO-8601 UTC lower bound, e.g. 2026-12-07T10:00:00Z"),
) -> list[dict[str, Any]]:
    if since:
        # Stored timestamps are fixed-format "YYYY-MM-DDTHH:MM:SS.mmmZ" (UTC) and compared as
        # strings, so normalise the bound to the same format (else "...00Z" > "...00.123Z").
        try:
            dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="since must be ISO-8601") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        since = dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return app.state.store.alerts(limit, cam_id, zone_name, since)


@app.get("/alerts/summary")
def alerts_summary() -> list[dict[str, Any]]:
    return app.state.store.summary()


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("API_PORT", "8000")))
