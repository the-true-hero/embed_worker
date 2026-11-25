"""Redis task consumer: download images and dispatch GPU inference.

Run this process in the embed-worker container. Model computation lives in inference.py;
task submission and completion notifications use Redis Streams.
"""

from __future__ import annotations

import hashlib
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from truehero.features import FeatureMetadata, InferenceRequest
from truehero.settings import QueueSettings
from truehero.storage import S3Client
from truehero.task_queue.consumer import TaskConsumer
from truehero.task_queue.producer import TaskProducer
from truehero.telemetry import DeviceMetricsCollector

from embed.config import settings
from embed.inference import DEVICE, MODEL, MODEL_ID, embedding_batch

QUEUE_NAME = settings.queue_name
IMAGE_STORE = S3Client()
_INFLIGHT = {}
_INFLIGHT_LOCK = threading.Lock()


def download_image(item: dict[str, str]) -> bytes:
    obj = IMAGE_STORE.get(item["key"])
    try:
        data = obj["Body"].read()
    finally:
        obj["Body"].close()
    if hashlib.sha256(data).hexdigest() != item["id"]:
        raise ValueError("image checksum mismatch")
    return data


def infer_images(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Share futures across overlapping tasks; discard vectors when inference ends."""
    owned = {}
    futures = {}
    with _INFLIGHT_LOCK:
        for item in items:
            image_id = item.get("id")
            if not isinstance(image_id, str) or not IMAGE_STORE.ID.fullmatch(image_id):
                raise ValueError("image SHA256 is required")
        for item in items:
            image_id = item["id"]
            if image_id in futures:
                continue
            if image_id not in _INFLIGHT:
                _INFLIGHT[image_id] = Future()
                owned[image_id] = item
            futures[image_id] = _INFLIGHT[image_id]
    try:
        if owned:
            refs = list(owned.values())
            with ThreadPoolExecutor(max_workers=min(8, len(refs))) as pool:
                data = list(pool.map(download_image, refs))
            vectors = embedding_batch(data)
            if len(vectors) != len(refs):
                raise RuntimeError("inference returned an unexpected vector count")
            for item, vector in zip(refs, vectors):
                futures[item["id"]].set_result(vector)
    except BaseException as exc:
        for image_id in owned:
            if not futures[image_id].done():
                futures[image_id].set_exception(exc)
        raise
    finally:
        with _INFLIGHT_LOCK:
            for image_id in owned:
                del _INFLIGHT[image_id]
    return [
        {
            "id": item["id"],
            "vector": futures[item["id"]].result(),
            "feature_source": "inference",
            "feature_reused": item["id"] not in owned,
        }
        for item in items
    ]


def handle_inference_task(kind: str, payload: bytes) -> dict[str, Any]:
    if kind != "embedding_batch":
        raise ValueError("unsupported feature task: " + kind)
    request = InferenceRequest.model_validate_json(payload)
    if request.model_id != MODEL_ID:
        raise ValueError("requested model does not match feature worker")
    return {
        "model_id": MODEL_ID,
        "items": infer_images([item.model_dump() for item in request.items]),
    }


def main() -> None:
    """Run Redis consumers in this feature worker process."""
    print("feature worker ready", "model=" + str(MODEL), "device=" + DEVICE, flush=True)
    connection = replace(QueueSettings.from_env(), device=DEVICE)
    queue = TaskProducer(QUEUE_NAME, connection=connection)
    consumer = TaskConsumer(
        queue,
        handle_inference_task,
        workers=settings.task_concurrency,
        telemetry_provider=DeviceMetricsCollector().collect,
        result_ttl=3600,
        worker_metadata=FeatureMetadata(
            model_id=MODEL_ID, preprocessing=settings.preprocessing.value
        ).model_dump(),
    )
    consumer.start()
    stop_requested = False

    def request_stop(signum, frame):
        # Signal callbacks must not acquire threading locks: a signal can arrive
        # while the main thread holds the same Event/Condition lock.
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not stop_requested:
            time.sleep(0.2)
    finally:
        if consumer.close():
            queue.close()
            IMAGE_STORE.close()


if __name__ == "__main__":
    main()
