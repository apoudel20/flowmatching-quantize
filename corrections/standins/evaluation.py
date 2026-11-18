"""Image-quality metrics for the correction study (stand-in for the team's evaluator).

Real-reference metrics use clean-fid InceptionV3 features of 32x32 PNGs against the CIFAR-10 test images, like
benchmarks/flux3_cifar10_fp: FID, KID (100 subsets of up to 1000, numpy seed 0) and coverage (Naeem et al. 2020,
k = 5). Full-precision-referenced KID and all bootstrap intervals use the full-sample unbiased estimator with the
KID cubic kernel and resample the shared noise ids, so differences between conditions are paired.
"""
from pathlib import Path

import numpy as np
import torch


def save_pngs(images, folder):
    """images: uint8 [N, H, W, 3]; file names are the zero-padded noise index, which pairs conditions."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images.numpy()):
        Image.fromarray(image).save(folder / f'{i:06d}.png')


def folder_features(folder, device, batch=256, model=None):
    from cleanfid import fid
    files = sorted(str(p) for p in Path(folder).glob('*.png'))
    model = model or fid.build_feature_extractor('clean', torch.device(device), use_dataparallel=False)
    return fid.get_files_features(files, model=model, num_workers=0, batch_size=batch,
                                  device=torch.device(device), mode='clean', verbose=False)


def fid_score(fake, real):
    from cleanfid import fid
    return float(fid.frechet_distance(fake.mean(0), np.cov(fake, rowvar=False), real.mean(0), np.cov(real, rowvar=False)))


def kid_score(fake, real, seed=0):
    from cleanfid import fid
    np.random.seed(seed)
    return float(fid.kernel_distance(fake, real))


def coverage(fake, real, k=5, device='cpu'):
    """Fraction of real samples whose k-nearest-real-neighbour ball contains at least one generated sample."""
    r, f = torch.from_numpy(real).float().to(device), torch.from_numpy(fake).float().to(device)
    radius = torch.cat([torch.cdist(part, r).kthvalue(k + 1, dim=1).values for part in r.split(2048)])
    nearest = torch.cat([torch.cdist(part, f).min(dim=1).values for part in r.split(2048)])
    return float((nearest < radius).float().mean())


def kernel(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


class RealMMD:
    """Unbiased squared MMD between generated samples (bootstrap counts w) and a fixed real reference set."""

    def __init__(self, fake, real, device):
        f, r = torch.from_numpy(fake).double().to(device), torch.from_numpy(real).double().to(device)
        self.kff = kernel(f, f)
        self.diagonal = self.kff.diagonal().clone()
        self.cross = kernel(f, r).mean(1)
        m = r.shape[0]
        krr = kernel(r, r)
        self.real = float((krr.sum() - krr.diagonal().sum()) / (m * (m - 1)))
        del krr

    def value(self, w=None):
        n = self.kff.shape[0]
        w = torch.ones(n, dtype=torch.float64, device=self.kff.device) if w is None else w
        within = (w @ self.kff @ w - (w * w * self.diagonal).sum()) / (w.sum() ** 2 - (w * w).sum())
        return float(within + self.real - 2 * (w @ self.cross) / w.sum())

    def values(self, W):
        """The estimate for every row of bootstrap counts W [R, N]."""
        total, square = W.sum(1), (W * W).sum(1)
        within = (((W @ self.kff) * W).sum(1) - (W * W) @ self.diagonal) / (total ** 2 - square)
        return (within + self.real - 2 * (W @ self.cross) / total).tolist()


class PairedMMD:
    """Unbiased squared MMD between two sets paired by noise id, using only pairs of different ids."""

    def __init__(self, x, y, device):
        x, y = torch.from_numpy(x).double().to(device), torch.from_numpy(y).double().to(device)
        kxy = kernel(x, y)
        self.h = kernel(x, x) + kernel(y, y) - kxy - kxy.T
        self.diagonal = self.h.diagonal().clone()

    def value(self, w=None):
        n = self.h.shape[0]
        w = torch.ones(n, dtype=torch.float64, device=self.h.device) if w is None else w
        return float((w @ self.h @ w - (w * w * self.diagonal).sum()) / (w.sum() ** 2 - (w * w).sum()))

    def values(self, W):
        total, square = W.sum(1), (W * W).sum(1)
        return ((((W @ self.h) * W).sum(1) - (W * W) @ self.diagonal) / (total ** 2 - square)).tolist()


def bootstrap_counts(n, replicates, seed, device):
    g = torch.Generator().manual_seed(seed)
    return [torch.bincount(torch.randint(n, (n,), generator=g), minlength=n).double().to(device) for _ in range(replicates)]


def interval(values, level=0.95):
    low, high = np.quantile(np.asarray(values, dtype=np.float64), [(1 - level) / 2, (1 + level) / 2])
    return [float(low), float(high)]
