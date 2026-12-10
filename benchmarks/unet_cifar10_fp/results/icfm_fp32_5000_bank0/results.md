| Model | Method | Precision | N | Steps | FID_real | KID_x1000_real | Coverage_real | sampler_seconds_per_image_mean | peak_allocated_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TorchCFM ICFM UNet | full_precision | FP32 (TF32 disabled) | 5000 | 50 | 12.4039 | 3.4693 | 0.7739 | 0.0509 | 3.7835 |

Reference: all 10000 real CIFAR-10 test images; generated images are native 32x32 RGB. KID is multiplied by 1000. Coverage uses k=5. Timing is warm FP32 Euler sampling, excluding transfers, loading, PNG saving and metrics; batch size is recorded in plan.json. This protocol matches the team correction study, not the upstream training-reference FID protocol. Metrics are point estimates from one noise bank, not confidence intervals.
