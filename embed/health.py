"""Check this container's Redis worker heartbeat without loading the model."""

from __future__ import annotations

import json
import socket
import time
from typing import Optional

import redis
from truehero.settings import QueueSettings, queue_key_prefix

from embed.config import settings


def worker_is_alive(
    client: redis.Redis, hostname: Optional[str] = None, now: Optional[float] = None
) -> bool:
    hostname = hostname or socket.gethostname()
    now = time.time() if now is None else now
    for raw in client.hvals(f"{queue_key_prefix(settings.queue_name)}:workers"):
        worker = json.loads(raw)
        device = str(worker.get("device", ""))
        if (
            worker.get("host") == hostname
            and (device == "cpu" or device.startswith("cuda"))
            and now - float(worker.get("heartbeat", 0)) <= 15
        ):
            return True
    return False


def main() -> None:
    connection = QueueSettings.from_env()
    with redis.Redis.from_url(
        connection.redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    ) as client:
        raise SystemExit(0 if worker_is_alive(client) else 1)


if __name__ == "__main__":
    main()
