# edgeseg-e00-baseline experiment report

**Objective:** Unavailable (not recorded in MLflow)

## Model and dataset configuration

| Metric | Value |
| --- | ---: |
| amp | True |
| augment | False |
| batch_size | 8.000000 |
| checkpoint_upload_interval | 5.000000 |
| data_root | /kaggle/input/datasets/carlolepelaars/camvid/CamVid |
| dataset_fingerprinting | False |
| determinism_mode | warn |
| deterministic | warn |
| encoder | tu-mobilenetv3_large_100 |
| encoder_weights | imagenet |
| epochs | 30.000000 |
| experiment | edgeseg-e00-baseline |
| global_batch | 16.000000 |
| height | 720.000000 |
| ignore_class | Void |
| learning_rate | 0.000100 |
| loss | ce |
| output_dir | /kaggle/working/runs |
| profile | False |
| profile_run | False |
| resume | None |
| seed | 42.000000 |
| width | 960.000000 |
| workers | 2.000000 |
| world_size | 2.000000 |

Dataset identity is the configured `data_root`; an immutable dataset fingerprint was not recorded unless `dataset_fingerprinting` is enabled in the run.

## Training metrics

| Metric | Value |
| --- | ---: |
| Final training loss | 0.319929 |
| Training mIoU | 0.340293 |
| Total training duration | 2106.766 seconds |

## Validation metrics

| Metric | Value |
| --- | ---: |
| Best validation mIoU | 0.331701 |
| Best epoch (1-based) | 29 |
| Validation loss at best epoch | 0.359090 |
| Validation IoU: Animal | 0.000000 |
| Validation IoU: Archway | 0.000000 |
| Validation IoU: Bicyclist | 0.572080 |
| Validation IoU: Bridge | 0.000000 |
| Validation IoU: Building | 0.874250 |
| Validation IoU: Car | 0.727721 |
| Validation IoU: CartLuggagePram | 0.000000 |
| Validation IoU: Child | 0.000000 |
| Validation IoU: Column_Pole | 0.048808 |
| Validation IoU: Fence | 0.664784 |
| Validation IoU: LaneMkgsDriv | 0.286522 |
| Validation IoU: LaneMkgsNonDriv | 0.000000 |
| Validation IoU: Misc_Text | 0.350101 |
| Validation IoU: MotorcycleScooter | 0.000000 |
| Validation IoU: OtherMoving | 0.404271 |
| Validation IoU: ParkingBlock | 0.000000 |
| Validation IoU: Pedestrian | 0.405952 |
| Validation IoU: Road | 0.916127 |
| Validation IoU: RoadShoulder | 0.045551 |
| Validation IoU: SUVPickupTruck | 0.008952 |
| Validation IoU: Sidewalk | 0.834116 |
| Validation IoU: SignSymbol | 0.000000 |
| Validation IoU: Sky | 0.918544 |
| Validation IoU: TrafficCone | 0.000000 |
| Validation IoU: TrafficLight | 0.423395 |
| Validation IoU: Train | Unavailable |
| Validation IoU: Tree | 0.811156 |
| Validation IoU: Truck_Bus | 0.000000 |
| Validation IoU: Tunnel | Unavailable |
| Validation IoU: VegetationMisc | 0.632406 |
| Validation IoU: Wall | 0.694598 |

Training metric steps are zero-based epoch indices; the report displays the selected best epoch as one-based. Validation loss is read at that same step.

## Test metrics

| Metric | Value |
| --- | ---: |
| Test mIoU | 0.299730 |
| Pixel accuracy | 0.879952 |
| Test loss | 0.441364 |
| IoU: Animal | 0.000000 |
| IoU: Archway | 0.000000 |
| IoU: Bicyclist | 0.430604 |
| IoU: Bridge | 0.000000 |
| IoU: Building | 0.837389 |
| IoU: Car | 0.690170 |
| IoU: CartLuggagePram | 0.000000 |
| IoU: Child | 0.000000 |
| IoU: Column_Pole | 0.029048 |
| IoU: Fence | 0.587251 |
| IoU: LaneMkgsDriv | 0.265598 |
| IoU: LaneMkgsNonDriv | 0.000000 |
| IoU: Misc_Text | 0.193522 |
| IoU: MotorcycleScooter | 0.000000 |
| IoU: OtherMoving | 0.415161 |
| IoU: ParkingBlock | 0.002383 |
| IoU: Pedestrian | 0.330622 |
| IoU: Road | 0.898817 |
| IoU: RoadShoulder | 0.041714 |
| IoU: SUVPickupTruck | 0.000289 |
| IoU: Sidewalk | 0.762778 |
| IoU: SignSymbol | 0.000000 |
| IoU: Sky | 0.915856 |
| IoU: TrafficCone | 0.000000 |
| IoU: TrafficLight | 0.347772 |
| IoU: Tree | 0.784890 |
| IoU: Truck_Bus | 0.000000 |
| IoU: VegetationMisc | 0.576132 |
| IoU: Wall | 0.582175 |

Evaluation run: `74239e181ac145618c2109c1247db037`
Checkpoint used: `/kaggle/working/best.pt`
Checkpoint SHA-256: `c4c6d92ee9f2fd1b287fca8adc16c7ea989040e84780c810d1e63ee467892e5c`

## Best checkpoint and epoch

| Metric | Value |
| --- | ---: |
| Best checkpoint | best.pt (MLflow artifact) |
| Best epoch (1-based) | 29 |

## Reproducibility metadata

| Metric | Value |
| --- | ---: |
| Training run ID | 76a2f28eb71447139c3b46cea6005f72 |
| Evaluation run ID | 74239e181ac145618c2109c1247db037 |
| Experiment ID | 4.000000 |
| Git commit SHA | 65d8552cf85765d7ce70daf14d06d08de0cbbecd |
| Dataset root | /kaggle/input/datasets/carlolepelaars/camvid/CamVid |
| Dataset fingerprint SHA-256 | Unavailable |
| Dataset fingerprinting enabled | False |

## MLflow run references

- Training: `76a2f28eb71447139c3b46cea6005f72` (experiment `4`)
- Evaluation: `74239e181ac145618c2109c1247db037` (linked to training `76a2f28eb71447139c3b46cea6005f72`)

## Limitations and missing information

- Per-class IoU is unavailable for a class when its confusion-matrix union is zero; the evaluator records that value as NaN. NaN is displayed as unavailable and is not treated as zero.
- Any unavailable value means it was absent, non-finite, or not retrievable from MLflow; no performance values are inferred.
- Experiment objective was not recorded in MLflow.