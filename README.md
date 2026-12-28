# EdgeSeg

Config driven CamVid semantic segmentation with DeepLabV3+ and a MobileNetV3 Large encoder. Python 3.10+ and PyTorch are required.

## Install and configure

Install a CUDA compatible PyTorch build, then install the project:

```bash
pip install -r requirements.txt
pip install -e .
```

The default config uses `data/CamVid` and `runs`, so it contains no machine specific dataset paths. The dataset root must contain `class_dict.csv`, `train`, `train_labels`, `val`, `val_labels`, `test`, and `test_labels`. CSV columns are `name,r,g,b`. Near-palette mask pixels are mapped to their closest class when their RGB Euclidean distance is at most `mask_color_tolerance` (default 64). Equidistant colors are treated as Void because their class cannot be determined from RGB alone; colors farther away fail explicitly. Repairs and ignored ambiguous pixels emit a warning. Void is excluded and other classes are remapped contiguously. Image resize uses `(width, height)` while config fields are named `height` and `width`.

## Train

```bash
python scripts/train.py --config configs/baseline.yaml
```

For two GPUs, batch size is per GPU:

```bash
torchrun --standalone --nproc-per-node=2 scripts/train.py --config configs/baseline.yaml
```

Pass local dataset and output locations without editing the config:

```bash
python scripts/train.py --config configs/baseline.yaml --data-root /path/to/CamVid --output-dir runs
```

`configs/smoke_test.yaml` is the default one epoch smoke experiment. Profiling is disabled there; enable it with `--profile` for a dedicated trace run. Validation mIoU selects the best checkpoint. DDP drops incomplete training batches and validates on rank zero without padding. AMP is enabled only on CUDA.

## MLflow and artifacts

Set `MLFLOW_TRACKING_URI` and, when required, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in the environment or Kaggle secrets. Never put credentials in YAML or notebook source. MLflow credentials are not included in the run manifest. Without a remote URI, MLflow uses its configured local store.

Every epoch writes `latest.pt` locally; `best.pt` is updated locally when validation mIoU improves. `checkpoint_upload_interval` controls `latest.pt` upload cadence, and the final epoch is always uploaded. Updated best checkpoints are uploaded as they change so remote interrupted recovery can retain the best model; successful training also uploads the final best file, with unchanged artifact versions deduplicated. Confusion matrices, config, reproducibility manifest, rank zero logs, system samples, and profiler traces when enabled are tracked as artifacts. Resume creates a new MLflow run tagged with `parent_run_id`.

## Resume and evaluate

Resume from a local checkpoint:

```bash
python scripts/train.py --config configs/baseline.yaml --resume runs/RUN_ID/latest.pt
```

Or download `latest.pt` from an MLflow run and resume it:

```bash
python scripts/train.py --config configs/baseline.yaml --resume-mlflow-run MLflow_RUN_ID
```

Keep the original `epochs` value when resuming so the cosine scheduler retains its original horizon. Recovery is at epoch boundaries and restores model, optimizer, scheduler, scaler, per rank RNG state, completed epoch and best validation mIoU. For a local resume, a sibling `best.pt` is carried into the new output directory. Checkpoints should come from trusted sources and use the same world size, dataset class mapping, and compatible training config.

Evaluate validation by default. Request the held out test split explicitly; add `--mlflow` to create a separate evaluation run in the configured experiment. `--training-run-id` records and tags the originating training run.

```bash
python scripts/evaluate.py --config configs/baseline.yaml --checkpoint runs/RUN_ID/best.pt --split test --mlflow --training-run-id MLflow_RUN_ID
```

After a successful test evaluation with `--mlflow` and `--training-run-id`, evaluation writes `experiments/E00/results.md` (or the matching `E01` directory) from the training and evaluation MLflow runs. To regenerate a report later, or create a training and validation report before test evaluation, use:

```bash
python scripts/generate_report.py \
    --training-run-id TRAIN_RUN_ID \
    --evaluation-run-id EVALUATION_RUN_ID \
    --output experiments/E00/results.md
```

`--evaluation-run-id` is optional; if omitted, the generator looks for a linked test evaluation run and otherwise writes a partial report. The generator reads MLflow metric history, selects the best validation mIoU epoch, and reads validation loss at that epoch. It displays missing and NaN values as unavailable; NaN per-class IoU means that class had zero union in the confusion matrix and is not reported as zero. A dataset root is included as the dataset identity; an immutable dataset fingerprint is available only when training recorded dataset fingerprinting.

Do not tune on test results.

## Kaggle smoke and recovery commands

These commands assume the CamVid Kaggle dataset is mounted at the path below and the repository is in `/kaggle/working/EdgeSeg`:

```bash
cd /kaggle/working/EdgeSeg
torchrun --standalone --nproc-per-node=2 scripts/train.py --config configs/smoke_test.yaml --data-root /kaggle/input/datasets/carlolepelaars/camvid/CamVid --output-dir /kaggle/working/runs
```

For an interrupted recovery integration run, use a baseline config with its normal full `epochs` value. Let at least one epoch complete, interrupt training, find the run directory containing `latest.pt`, then restart with the same config and world size. The latest checkpoint contains only completed epoch state:

```bash
torchrun --standalone --nproc-per-node=2 scripts/train.py --config configs/baseline.yaml --data-root /kaggle/input/datasets/carlolepelaars/camvid/CamVid --output-dir /kaggle/working/runs
```

```bash
torchrun --standalone --nproc-per-node=2 scripts/train.py --config configs/baseline.yaml --data-root /kaggle/input/datasets/carlolepelaars/camvid/CamVid --output-dir /kaggle/working/runs --resume /kaggle/working/runs/RUN_ID/latest.pt
```

The resume process uses the same total epoch count, so it continues at the next epoch and keeps the original cosine schedule. For remote recovery, replace `--resume PATH` with `--resume-mlflow-run MLflow_RUN_ID`.

## Profiling and reproducibility

Run `python scripts/profile.py --config configs/baseline.yaml` for a scheduled PyTorch trace in the first epoch. Inspect it with Perfetto. Profiling is disabled during standard baseline training. Trace directories include rank IDs to avoid collisions. System monitoring is rank zero only; peak GPU memory is the maximum allocated value across ranks. Throughput uses total images across ranks divided by synchronized elapsed time. CE and weighted CE loss are aggregated by their valid pixel denominator; CE plus Dice reports a valid pixel weighted average of batch objectives because Dice is batch coupled.

`deterministic` accepts `strict`, `warn`, or `off`; `warn` is the default. Existing boolean values remain accepted (`true` maps to warn, matching the previous warn only behavior; `false` maps to off). Worker RNGs derive from the rank seeded PyTorch worker seeds. Exact reproducibility across hardware and software versions is not guaranteed.

## Experiment protocol

Commit code, freeze the dataset and dependencies, run smoke tests, then establish a single GPU baseline. Copy the baseline YAML into `configs/experiments` for controlled changes. Compare validation mIoU and throughput; only evaluate the selected final model on test. Defaults (AdamW, cosine schedule, Void ignored) are proposed baseline choices, not verified matches to an earlier notebook.
