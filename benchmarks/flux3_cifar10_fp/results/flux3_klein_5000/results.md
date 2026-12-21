| Model | Method | Precision | N | FID_real | KID_x1000_real | CLIP_cosine | CLIP_IQA | ImageReward | seconds_per_image_median | peak_allocated_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flux3-klein | full_precision | BF16 unquantized; VAE FP32 | 5000 | 108.2924 | 24.4484 | - | - | - | 4.9013 | 21.9997 |

FID/KID reference: real CIFAR-10 test images. Generated images are downsampled to 32x32. Quality scores use native outputs and the original class requests. CLIP cosine is unscaled, unclamped similarity, not a 0–100 CLIPScore implementation. Missing metrics are uncomputed. This is a custom class-prompted evaluation.
