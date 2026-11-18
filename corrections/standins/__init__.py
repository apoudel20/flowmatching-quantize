"""Stand-ins for the other workstreams so the correction study runs end to end today.

torchcfm_cifar   full-precision checkpoint loading and the velocity interface    (owner: baseline reproduction)
fake_quant       a minimal simulated W4A8 quantizer                              (owner: quantization)
evaluation       KID / FID / coverage and full-precision-referenced KID          (owner: evaluation)

Each is deliberately small and documented. Replace them with the owners' implementations when those land; the
corrections only need velocity(x, t) callables and image tensors.
"""
