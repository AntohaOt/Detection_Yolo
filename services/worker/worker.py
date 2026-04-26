from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pika


RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
RABBITMQ_PORT = int(os.getenv("RABBITMQ_PORT", "5672"))
RABBITMQ_USER = os.getenv("RABBITMQ_USER", "guest")
RABBITMQ_PASS = os.getenv("RABBITMQ_PASS", "guest")
QUEUE_NAME = os.getenv("QUEUE_NAME", "video_jobs")
DLQ_NAME = os.getenv("DLQ_NAME", "video_jobs_dlq")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
JOB_DIR = Path(os.getenv("JOB_DIR", "jobs")).resolve()
PROJECT_DIR = Path(os.getenv("PROJECT_DIR", ".")).resolve()

JOB_DIR.mkdir(parents=True, exist_ok=True)


def rabbit_connection() -> pika.BlockingConnection:
    creds = pika.PlainCredentials(RABBITMQ_USER, RABBITMQ_PASS)
    params = pika.ConnectionParameters(host=RABBITMQ_HOST, port=RABBITMQ_PORT, credentials=creds)
    return pika.BlockingConnection(params)


def job_file(job_id: str) -> Path:
    return JOB_DIR / f"{job_id}.json"


def set_status(job_id: str, status: str, extra: dict | None = None) -> None:
    payload = {
        "job_id": job_id,
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload.update(extra)
    job_file(job_id).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_detection(job: dict) -> dict:
    job_id = job["job_id"]
    video_name = job["video_name"]
    model_path = job["model_path"]
    conf = str(job.get("conf", 0.5))

    out_dir = f"map_output/{Path(video_name).stem}_{job_id[:8]}"
    out_html = f"{out_dir}/detections_map.html"
    out_video = f"{out_dir}/detections_annotated.mp4"
    out_png = f"{out_dir}/detections_map.png"
    shots = f"{out_dir}/detection_screenshots"

    # In containerized environments CUDA may be unavailable; default to CPU.
    # Set WORKER_DEVICE=0 (or another value) to override.
    device = os.getenv("WORKER_DEVICE", "cpu").strip() or "cpu"

    cmd = [
        "python",
        "detect_people_map.py",
        "--video",
        video_name,
        "--model",
        model_path,
        "--out-dir",
        out_dir,
        "--device",
        device,
        "--conf",
        conf,
        "--tracker",
        "bytetrack.yaml",
        "--min-track-hits",
        "20",
        "--merge-gap-sec",
        "4",
        "--merge-dist-m",
        "25",
        "--progress-every",
        "100",
        "--out-html",
        out_html,
        "--out-video",
        out_video,
        "--out-png",
        out_png,
        "--screenshots-dir",
        shots,
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:] or proc.stdout[-2000:] or "unknown detection error")
    return {
        "out_dir": out_dir,
        "html": out_html,
        "video": out_video,
        "png": out_png,
        "screenshots_dir": shots,
    }


def main() -> None:
    print("worker: starting, waiting for jobs ...", flush=True)
    while True:
        try:
            conn = rabbit_connection()
            ch = conn.channel()
            ch.queue_declare(queue=QUEUE_NAME, durable=True)
            ch.queue_declare(queue=DLQ_NAME, durable=True)

            def callback(channel, method, _props, body: bytes) -> None:
                msg = json.loads(body.decode("utf-8"))
                job_id = msg.get("job_id", "unknown")
                retries = int(msg.get("retries", 0))
                try:
                    set_status(job_id, "running", {"payload": msg})
                    out = run_detection(msg)
                    set_status(job_id, "done", {"payload": msg, "outputs": out})
                    channel.basic_ack(delivery_tag=method.delivery_tag)
                except Exception as e:
                    if retries < MAX_RETRIES:
                        msg["retries"] = retries + 1
                        set_status(job_id, "retrying", {"payload": msg, "error": str(e)})
                        channel.basic_publish(
                            exchange="",
                            routing_key=QUEUE_NAME,
                            body=json.dumps(msg).encode("utf-8"),
                            properties=pika.BasicProperties(delivery_mode=2),
                        )
                        channel.basic_ack(delivery_tag=method.delivery_tag)
                    else:
                        set_status(job_id, "failed", {"payload": msg, "error": str(e)})
                        channel.basic_publish(
                            exchange="",
                            routing_key=DLQ_NAME,
                            body=json.dumps(msg).encode("utf-8"),
                            properties=pika.BasicProperties(delivery_mode=2),
                        )
                        channel.basic_ack(delivery_tag=method.delivery_tag)

            ch.basic_qos(prefetch_count=1)
            ch.basic_consume(queue=QUEUE_NAME, on_message_callback=callback, auto_ack=False)
            ch.start_consuming()
        except Exception as e:
            print(f"worker: connection/problem {e}, retry in 5s", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
