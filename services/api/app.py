from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pika
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
RABBITMQ_PORT = int(os.getenv("RABBITMQ_PORT", "5672"))
RABBITMQ_USER = os.getenv("RABBITMQ_USER", "guest")
RABBITMQ_PASS = os.getenv("RABBITMQ_PASS", "guest")
QUEUE_NAME = os.getenv("QUEUE_NAME", "video_jobs")
JOB_DIR = Path(os.getenv("JOB_DIR", "jobs")).resolve()
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "map_output")).resolve()

JOB_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Drone CV Job API", version="0.1.0")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")


class CreateJobRequest(BaseModel):
    video_name: str = Field(..., description="Имя файла в data/video, например DJI_0569.MP4")
    model_path: str = Field(
        "models/runs_search/sard_finetune_e100/weights/best.pt",
        description="Путь до .pt модели",
    )
    conf: float = Field(0.5, ge=0.01, le=1.0)


def _rabbit_connection() -> pika.BlockingConnection:
    creds = pika.PlainCredentials(RABBITMQ_USER, RABBITMQ_PASS)
    params = pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT, credentials=creds)
    return pika.BlockingConnection(params)


def _job_file(job_id: str) -> Path:
    return JOB_DIR / f"{job_id}.json"


def _write_job_status(job_id: str, payload: dict) -> None:
    _job_file(job_id).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _status_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for jf in JOB_DIR.glob("*.json"):
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
            st = str(payload.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
        except Exception:
            counts["corrupted"] = counts.get("corrupted", 0) + 1
    return counts


def _safe_rel_artifact(path_str: str) -> str | None:
    p = Path(path_str)
    try:
        rel = p.relative_to(ARTIFACTS_DIR)
    except ValueError:
        rel = p
    rel_posix = rel.as_posix().lstrip("/")
    if rel_posix.startswith(".."):
        return None
    return rel_posix


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "api"}


@app.get("/queue/status")
def queue_status() -> dict:
    try:
        conn = _rabbit_connection()
        ch = conn.channel()
        q = ch.queue_declare(queue=QUEUE_NAME, durable=True, passive=True)
        conn.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Queue unavailable: {e}") from e

    return {
        "queue_name": QUEUE_NAME,
        "messages_ready": q.method.message_count,
        "consumers": q.method.consumer_count,
        "job_status_counts": _status_counts(),
    }


@app.get("/jobs")
def list_jobs(limit: int = Query(default=50, ge=1, le=500)) -> dict:
    items = sorted(JOB_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict] = []
    for jf in items[:limit]:
        try:
            out.append(json.loads(jf.read_text(encoding="utf-8")))
        except Exception:
            out.append({"job_id": jf.stem, "status": "corrupted"})
    return {"count": len(out), "items": out}


@app.post("/jobs")
def create_job(req: CreateJobRequest) -> dict:
    job_id = str(uuid.uuid4())
    payload = {
        "job_id": job_id,
        "video_name": req.video_name,
        "model_path": req.model_path,
        "conf": req.conf,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retries": 0,
    }
    try:
        conn = _rabbit_connection()
        ch = conn.channel()
        ch.queue_declare(queue=QUEUE_NAME, durable=True)
        ch.basic_publish(
            exchange="",
            routing_key=QUEUE_NAME,
            body=json.dumps(payload).encode("utf-8"),
            properties=pika.BasicProperties(delivery_mode=2),
        )
        conn.close()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Queue unavailable: {e}") from e

    _write_job_status(
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "payload": payload,
        },
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    jf = _job_file(job_id)
    if not jf.exists():
        raise HTTPException(status_code=404, detail="job not found")
    return json.loads(jf.read_text(encoding="utf-8"))


@app.get("/jobs/{job_id}/artifacts")
def get_job_artifacts(job_id: str) -> dict:
    jf = _job_file(job_id)
    if not jf.exists():
        raise HTTPException(status_code=404, detail="job not found")
    payload = json.loads(jf.read_text(encoding="utf-8"))
    outputs = payload.get("outputs", {}) if isinstance(payload, dict) else {}
    if not isinstance(outputs, dict):
        outputs = {}
    links: dict[str, str] = {}
    for key, value in outputs.items():
        if not isinstance(value, str):
            continue
        rel = _safe_rel_artifact(value)
        if rel:
            links[key] = f"/artifacts/{rel}"
    return {"job_id": job_id, "status": payload.get("status"), "links": links}
