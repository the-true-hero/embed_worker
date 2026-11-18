"""Model computation used by worker.py: preprocessing and batched inference.

Importing this module loads TorchScript onto the configured device.
The HTTP API must remain independent of this runtime.
"""

import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch
from PIL import Image, ImageOps

from embed.config import PREPROCESS_ID, settings

MODEL = settings.model_path

MODEL_SHA256 = hashlib.sha256(MODEL.read_bytes()).hexdigest()
MODEL_ID = MODEL_SHA256 + "/" + PREPROCESS_ID
DEVICE = (
    settings.device
    if settings.device != "auto"
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
torch.set_num_threads(settings.torch_threads)
MODEL_OBJECT = torch.jit.load(str(MODEL), map_location=DEVICE).eval()
if settings.optimize_inference:
    MODEL_OBJECT = torch.jit.optimize_for_inference(torch.jit.freeze(MODEL_OBJECT))
TRANSFORM = settings.preprocessing.build_transform()


def embedding(data):
    return embedding_batch([data])[0]


PREPARE_WORKERS = settings.prepare_workers
PREFETCH = settings.prefetch
MAX_BATCH = settings.max_batch
PREPARE_POOL = ThreadPoolExecutor(
    max_workers=PREPARE_WORKERS, thread_name_prefix="image-decode"
)
INFERENCE_SLOTS = threading.BoundedSemaphore(settings.inference_concurrency)
STREAM_LOCAL = threading.local()


def prepare(data):
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode == "RGB" and "transparency" not in image.info:
            return TRANSFORM(image)
        image = image.convert("RGBA")
        image = Image.alpha_composite(
            Image.new("RGBA", image.size, "white"), image
        ).convert("RGB")
        return TRANSFORM(image)


def infer(tensors):
    if DEVICE.startswith("cuda"):
        if not hasattr(STREAM_LOCAL, "stream"):
            STREAM_LOCAL.stream = torch.cuda.Stream(device=DEVICE)
            STREAM_LOCAL.stream.wait_stream(torch.cuda.default_stream(device=DEVICE))
        stream_context = torch.cuda.stream(STREAM_LOCAL.stream)
    else:
        stream_context = nullcontext()
    with INFERENCE_SLOTS, stream_context, torch.inference_mode():
        try:
            tensor = torch.stack(tensors).to(DEVICE)
            return MODEL_OBJECT(tensor).float().cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            if len(tensors) == 1:
                raise
    tensor = None
    torch.cuda.empty_cache()
    middle = len(tensors) // 2
    return infer(tensors[:middle]) + infer(tensors[middle:])


def embedding_batch(data_items):
    results = [None] * len(data_items)
    pending = {}
    next_index = 0
    try:
        while next_index < min(PREFETCH, len(data_items)):
            pending[next_index] = PREPARE_POOL.submit(prepare, data_items[next_index])
            next_index += 1
        for start in range(0, len(data_items), PREFETCH):
            groups = {}
            for index in range(start, min(start + PREFETCH, len(data_items))):
                tensor = pending.pop(index).result()
                groups.setdefault(tuple(tensor.shape), []).append((index, tensor))
                if next_index < len(data_items):
                    pending[next_index] = PREPARE_POOL.submit(
                        prepare, data_items[next_index]
                    )
                    next_index += 1
            for group in groups.values():
                for offset in range(0, len(group), MAX_BATCH):
                    chunk = group[offset : offset + MAX_BATCH]
                    vectors = infer([item[1] for item in chunk])
                    for (index, _), vector in zip(chunk, vectors):
                        results[index] = vector
    finally:
        for future in pending.values():
            future.cancel()
    if any(
        (len(v) != 512 or not all((abs(x) < float("inf") for x in v)) for v in results)
    ):
        raise ValueError("Model returned invalid 512-dimensional embeddings")
    return results
