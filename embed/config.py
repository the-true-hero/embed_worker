"""Environment configuration for this service."""

from dataclasses import dataclass
from pathlib import Path

from truehero.settings import boolean, integer, text

from embed.preprocessing import PreprocessingPolicy


@dataclass(frozen=True)
class Settings:
    queue_name: str
    model_path: Path
    preprocessing: PreprocessingPolicy
    device: str
    torch_threads: int
    optimize_inference: bool
    prepare_workers: int
    prefetch: int
    max_batch: int
    inference_concurrency: int
    task_concurrency: int


def load_settings() -> Settings:
    value = text("PREPROCESSING", "small_288")
    try:
        policy = PreprocessingPolicy(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in PreprocessingPolicy)
        raise ValueError(f"PREPROCESSING must be one of: {choices}") from exc
    return Settings(
        preprocessing=policy,
        queue_name=text("FEATURE_QUEUE_NAME", "features"),
        model_path=Path(
            text(
                "MODEL",
                str(
                    Path(__file__).with_name(
                        "all-layers-b4096-linear-projection-optimized.torchscript.pt"
                    )
                ),
            )
        ),
        device=text("DEVICE", "auto"),
        torch_threads=integer("TORCH_THREADS", 1, minimum=1),
        optimize_inference=boolean("OPTIMIZE_INFERENCE", True),
        prepare_workers=max(1, integer("PREPROCESS_WORKERS", 8)),
        prefetch=max(1, integer("PREFETCH", 16)),
        max_batch=max(1, integer("INFERENCE_BATCH", 8)),
        inference_concurrency=max(1, integer("INFERENCE_CONCURRENCY", 8)),
        task_concurrency=max(1, integer("FEATURE_TASK_CONCURRENCY", 16)),
    )


settings = load_settings()

# The default preserves the existing small_288 model identity.
PREPROCESS_ID = settings.preprocessing.identifier
