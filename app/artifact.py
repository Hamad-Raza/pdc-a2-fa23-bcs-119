"""Validate that the metrics belong to the exact model being served."""
import hashlib
import math
from pathlib import Path

REQUIRED = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_metrics(metrics, student_id="FA23-BCS-119"):
    if any(key not in metrics for key in REQUIRED):
        raise ValueError("Missing required /accuracy fields")
    for name, low, high in (("accuracy", 0, 1), ("train_minutes", 0, float("inf"))):
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    if metrics["train_minutes"] <= 0 or type(metrics["gpus"]) is not int or metrics["gpus"] != 2:
        raise ValueError("Training must record a positive duration and two GPUs")
    if metrics["student_id"] != student_id:
        raise ValueError("Wrong student ID")
    for key in ("model_version", "trained_on_batch"):
        if not isinstance(metrics[key], str) or not metrics[key]:
            raise ValueError(f"Invalid {key}")
    return metrics


def validate_artifact(folder, student_id="FA23-BCS-119"):
    import json
    folder = Path(folder)
    metrics = validate_metrics(json.loads((folder / "metrics.json").read_text()), student_id)
    if metrics.get("model_sha256") != sha256(folder / "model.pt"):
        raise ValueError("model.pt does not match metrics.json")
    return metrics
