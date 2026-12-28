"""Build deterministic experiment reports from existing MLflow runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "Unavailable (NaN)"


def _history(client, run_id: str, key: str) -> list:
    try:
        points = client.get_metric_history(run_id, key)
    except (MlflowException, KeyError):
        return []
    return sorted(points, key=lambda item: (getattr(item, "step", 0),
                                           getattr(item, "timestamp", 0)))


def _at_step(client, run_id: str, key: str, step: int | None):
    if step is None:
        return None
    points = [point for point in _history(client, run_id, key)
              if getattr(point, "step", None) == step]
    return points[-1].value if points else None


def _last_value(client, run_id: str, key: str):
    points = _history(client, run_id, key)
    return points[-1].value if points else None


def _best_validation(client, run_id: str):
    points = [point for point in _history(client, run_id, "val/miou")
              if _finite(getattr(point, "value", None))]
    if not points:
        return None, None
    best = max(points, key=lambda point: (float(point.value), -int(point.step)))
    return int(best.step), float(best.value)


def _run_params(run) -> dict:
    return dict(getattr(getattr(run, "data", None), "params", {}) or {})


def _run_tags(run) -> dict:
    return dict(getattr(getattr(run, "data", None), "tags", {}) or {})


def _training_duration(run):
    info = run.info
    start = getattr(info, "start_time", None)
    end = getattr(info, "end_time", None)
    if start is None or end is None:
        return None
    return max(0, int(end) - int(start)) / 1000.0


def _metric_history_keys(client, run_id: str, prefix: str) -> list[str]:
    """Find tracked class IoU keys from the stored run data without assuming a class list."""
    try:
        run = client.get_run(run_id)
        keys = list((getattr(run.data, "metrics", {}) or {}).keys())
    except (MlflowException, KeyError):
        keys = []
    class_keys = [key for key in keys if key.startswith(prefix)]
    # Some clients only expose the latest-value metric map; histories are recovered below
    # by configured class names when those were logged as params by evaluation/training.
    return sorted(class_keys)


def _class_values(client, run_id: str, prefix: str, names: list[str] | None = None,
                  step: int | None = None) -> list[tuple[str, Any]]:
    run = client.get_run(run_id)
    metrics = getattr(run.data, "metrics", {}) or {}
    keys = set(_metric_history_keys(client, run_id, prefix))
    if names:
        keys.update(f"{prefix}{name}" for name in names)
    if not keys:
        keys.update(key for key in metrics if key.startswith(prefix))
    result = []
    for key in sorted(keys):
        value = _at_step(client, run_id, key, step) if step is not None else _last_value(client, run_id, key)
        result.append((key[len(prefix):], value))
    return result


def _linked_evaluation(client, training_run_id: str, evaluation_run_id: str | None):
    if evaluation_run_id:
        try:
            candidate = client.get_run(evaluation_run_id)
        except (MlflowException, KeyError):
            return None, f"Evaluation run `{evaluation_run_id}` was not found."
        params, tags = _run_params(candidate), _run_tags(candidate)
        linked = params.get("training_run_id") == training_run_id or tags.get("parent_run_id") == training_run_id
        if not linked:
            return None, f"Evaluation run `{evaluation_run_id}` is not linked to the requested training run."
        return candidate, None

    # Older MLflow versions support the parent_run_id tag filter used by Tracker.
    training = client.get_run(training_run_id)
    experiment_id = str(training.info.experiment_id)
    try:
        candidates = client.search_runs([experiment_id],
                                        filter_string=f"tags.parent_run_id = '{training_run_id}'")
    except (MlflowException, KeyError):
        candidates = []
    eligible = []
    for candidate in candidates:
        params = _run_params(candidate)
        metrics = getattr(candidate.data, "metrics", {}) or {}
        if (params.get("training_run_id") == training_run_id or
                _run_tags(candidate).get("parent_run_id") == training_run_id) and any(
                    key.startswith("test/") for key in metrics):
            eligible.append(candidate)
    eligible.sort(key=lambda run: (getattr(run.info, "start_time", 0) or 0,
                                   str(run.info.run_id)), reverse=True)
    return (eligible[0], None) if eligible else (None, None)


def _config(params: dict) -> dict[str, str]:
    # Training params are the validated configuration plus a few safe run controls.
    allowed = {
        "data_root", "output_dir", "experiment", "seed", "height", "width", "batch_size",
        "workers", "epochs", "learning_rate", "encoder", "encoder_weights", "amp",
        "ignore_class", "loss", "augment", "deterministic", "profile",
        "dataset_fingerprinting", "checkpoint_upload_interval", "mask_color_tolerance",
        "world_size", "global_batch", "profile_run", "resume", "determinism_mode",
    }
    return {key: str(params[key]) for key in sorted(allowed) if key in params}


def _table(rows: list[tuple[str, Any]]) -> str:
    lines = ["| Metric | Value |", "| --- | ---: |"]
    for name, value in rows:
        safe_name = name.replace("|", "\\|")
        lines.append(f"| {safe_name} | {_fmt(value)} |")
    return "\n".join(lines)


def _render(client, training, evaluation, missing_evaluation_note: str | None) -> str:
    train_id = training.info.run_id
    params = _config(_run_params(training))
    tags = _run_tags(training)
    experiment_name = params.get("experiment") or "Unavailable"
    objective = tags.get("objective") or _run_params(training).get("objective") or "Unavailable (not recorded in MLflow)"
    best_step, best_miou = _best_validation(client, train_id)
    duration = _training_duration(training)
    duration_value = None if duration is None else f"{duration:.3f} seconds"

    lines = [f"# {experiment_name} experiment report", "", f"**Objective:** {objective}", "",
             "## Model and dataset configuration", ""]
    lines.append(_table([(key, value) for key, value in params.items()]))
    lines.extend(["", ("Dataset identity is the configured `data_root`; an immutable dataset fingerprint "
                  "was not recorded unless `dataset_fingerprinting` is enabled in the run."), "",
                  "## Training metrics", "",
                  _table([("Final training loss", _last_value(client, train_id, "train/loss")),
                          ("Training mIoU", _last_value(client, train_id, "train/miou")),
                          ("Total training duration", duration_value)]), "",
                  "## Validation metrics", ""])
    validation_rows: list[tuple[str, Any]] = [
        ("Best validation mIoU", best_miou),
        ("Best epoch (1-based)", best_step + 1 if best_step is not None else None),
        ("Validation loss at best epoch", _at_step(client, train_id, "val/loss", best_step)),
    ]
    if best_step is not None:
        validation_rows.extend((f"Validation IoU: {name}", value)
                               for name, value in _class_values(client, train_id,
                                                               "val/iou/", step=best_step))
    lines.append(_table(validation_rows))
    lines.extend(["", ("Training metric steps are zero-based epoch indices; the report displays the selected "
                  "best epoch as one-based. Validation loss is read at that same step."), "",
                  "## Test metrics", ""])

    if evaluation is None:
        lines.append("Test metrics are unavailable because no linked test evaluation run was found.")
        if missing_evaluation_note:
            lines.extend(["", missing_evaluation_note])
    else:
        eval_id = evaluation.info.run_id
        evaluation_params = _run_params(evaluation)
        evaluation_metrics = getattr(evaluation.data, "metrics", {}) or {}
        if not any(key.startswith("test/") for key in evaluation_metrics):
            lines.append("Test metrics are unavailable because the linked evaluation run has no test metrics.")
        else:
            test_rows = [("Test mIoU", _last_value(client, eval_id, "test/miou")),
                         ("Pixel accuracy", _last_value(client, eval_id, "test/pixel_accuracy")),
                         ("Test loss", _last_value(client, eval_id, "test/loss"))]
            test_rows.extend((f"IoU: {name}", value)
                             for name, value in _class_values(client, eval_id, "test/iou/"))
            lines.append(_table(test_rows))
        lines.extend(["", f"Evaluation run: `{eval_id}`",
                      f"Checkpoint used: `{evaluation_params.get('checkpoint_path', 'Unavailable')}`",
                      f"Checkpoint SHA-256: `{evaluation_params.get('checkpoint_sha256', 'Unavailable')}`"])

    train_params = _run_params(training)
    train_tags = _run_tags(training)
    manifest = _manifest(client, train_id)
    git_sha = (train_params.get("git_commit_sha") or train_params.get("git_commit") or
               train_tags.get("git_commit_sha") or manifest.get("git_commit"))
    dataset_hashes = manifest.get("dataset_hashes")
    dataset_fingerprint = None
    if isinstance(dataset_hashes, dict) and dataset_hashes:
        serialized_hashes = json.dumps(dataset_hashes, sort_keys=True, separators=(",", ":"))
        dataset_fingerprint = hashlib.sha256(serialized_hashes.encode("utf-8")).hexdigest()
    best_checkpoint = "best.pt (MLflow artifact)" if "best.pt" in _artifact_names(client, train_id) else "Unavailable"
    lines.extend(["", "## Best checkpoint and epoch", "",
                  _table([("Best checkpoint", best_checkpoint),
                          ("Best epoch (1-based)", best_step + 1 if best_step is not None else None)]), "",
                  "## Reproducibility metadata", "",
                  _table([("Training run ID", train_id),
                          ("Evaluation run ID", evaluation.info.run_id if evaluation else None),
                          ("Experiment ID", getattr(training.info, "experiment_id", None)),
                          ("Git commit SHA", git_sha),
                          ("Dataset root", train_params.get("data_root")),
                          ("Dataset fingerprint SHA-256", dataset_fingerprint),
                          ("Dataset fingerprinting enabled", train_params.get("dataset_fingerprinting"))]), "",
                  "## MLflow run references", "",
                  f"- Training: `{train_id}` (experiment `{getattr(training.info, 'experiment_id', 'Unavailable')}`)"])
    if evaluation:
        lines.append(f"- Evaluation: `{evaluation.info.run_id}` (linked to training `{train_id}`)")
    lines.extend(["", "## Limitations and missing information", "",
                  ("- Per-class IoU is unavailable for a class when its confusion-matrix union is zero; "
                  "the evaluator records that value as NaN. NaN is displayed as unavailable and is "
                  "not treated as zero."),
                  ("- Any unavailable value means it was absent, non-finite, or not retrievable from MLflow; "
                  "no performance values are inferred.")])
    if objective.startswith("Unavailable"):
        lines.append("- Experiment objective was not recorded in MLflow.")
    if not git_sha:
        lines.append("- Git commit SHA was not recorded for this run.")
    if missing_evaluation_note:
        lines.append(f"- {missing_evaluation_note}")
    return "\n".join(lines).rstrip() + "\n"


def _artifact_names(client, run_id: str) -> set[str]:
    try:
        return {item.path.rsplit("/", 1)[-1] for item in client.list_artifacts(run_id)}
    except (MlflowException, KeyError):
        return set()


def _manifest(client, run_id: str) -> dict:
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = client.download_artifacts(run_id, "manifest.json", dst_path=temp_dir)
            return json.loads(Path(path).read_text(encoding="utf-8"))
    except (MlflowException, OSError, ValueError, KeyError):
        return {}


def generate_report(training_run_id: str, output_path: str | Path,
                    evaluation_run_id: str | None = None, client=None) -> Path:
    """Generate a Markdown report from MLflow run data and write it idempotently."""
    client = client or mlflow.tracking.MlflowClient()
    try:
        training = client.get_run(training_run_id)
    except (MlflowException, KeyError) as exc:
        raise ValueError(f"Training run {training_run_id!r} was not found in MLflow") from exc
    evaluation, note = _linked_evaluation(client, training_run_id, evaluation_run_id)
    content = _render(client, training, evaluation, note)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8", newline="\n")
    return output


def default_report_path(experiment_name: str, root: str | Path = "experiments") -> Path:
    match = re.search(r"e\s*0*(\d+)", experiment_name, re.IGNORECASE)
    label = f"E{int(match.group(1)):02d}" if match else re.sub(r"[^A-Za-z0-9_-]+", "-", experiment_name).strip("-")
    return Path(root) / label / "results.md"
