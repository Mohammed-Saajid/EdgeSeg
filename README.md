# EdgeSeg
Config-driven CamVid segmentation experiments. Python 3.10+, PyTorch, MLflow.

## Setup
Install a CUDA-compatible PyTorch build for your environment, then `pip install -r requirements.txt` and `pip install -e .`. Run `pytest -q`. On Kaggle clone the repository into `/kaggle/working/EdgeSeg` and open the runner notebook. Edit `configs/baseline.yaml` to point to the dataset root containing `class_dict.csv`, train/val/test and their `_labels` folders. CSV columns: name,r,g,b. Unknown colors fail explicitly. Void is excluded and other classes are remapped contiguously.

## Run
`python scripts/train.py --config configs/baseline.yaml`

For two GPUs: `torchrun --standalone --nproc-per-node=2 scripts/train.py --config configs/baseline.yaml`. Batch size is per GPU; halve it for a matched global batch comparison (minimum 2 per GPU). DDP drops incomplete training batches and validates on rank zero without padding. AMP is enabled on CUDA only. Validation selects best mIoU. For a smoke test copy the YAML, set epochs to 1 and encoder_weights to null if offline. Confirm input dimensions are supported by your installed SMP version; 384x480 is the default to accommodate stride checks.

## Tracking
Set MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD in environment or Kaggle secrets for a remote server. Otherwise MLflow uses its installed version's local default store; preserve that store and runs/ outside Kaggle. Never commit credentials. Checkpoint uploads each epoch can consume storage and bandwidth. Local artifacts include config, dataset hashes, dependency versions, logs, confusion matrices and checkpoints. System samples are JSONL uploaded on normal completion. Abrupt termination can lose unuploaded samples. `mlflow ui` opens the local tracking UI. Pin the resolved dependencies after the first successful smoke run; requirements are not a lockfile.

## Resume and evaluate
`python scripts/train.py --config configs/baseline.yaml --resume runs/RUN/latest.pt`
Resume only trusted checkpoints with the same config, world size and class mapping. Epoch-boundary resume starts a new tracking run; no mid-epoch recovery. `python scripts/evaluate.py --config configs/baseline.yaml --checkpoint runs/RUN/best.pt` evaluates the held-out test split. Do not tune on test results.

## Profiling
`python scripts/profile.py --config configs/baseline.yaml` captures a scheduled trace in the first epoch. Inspect traces with Perfetto. Profile runs are not throughput baselines. Epoch throughput excludes validation and artifact upload. Loss is an image-weighted average of batch losses, not an exact global pixel-weighted loss. DDP uses local batch normalization. Deterministic mode can reject unsupported CUDA operations; record any changes. Exact reproducibility across hardware is not guaranteed.

## Experiment protocol
Commit code, freeze dataset and dependencies, run smoke tests, then establish a single GPU baseline. Copy the baseline YAML into configs/experiments for each controlled change. Compare validation mIoU and throughput; only evaluate the selected final model on test. Defaults (AdamW, cosine schedule, Void ignored) are proposed baseline choices, not verified matches to an earlier notebook.

## Scope
Initial instrumentation includes epoch metrics, per-class IoU, confusion matrices, throughput, rank-zero peak allocated GPU memory, periodic CPU/RAM/GPU samples, environment manifest, and scheduled operator traces. Step-level gradient norms, prediction visualizations, exact per-stage timing, automatic remote recovery and full GPU integration tests remain future work.
