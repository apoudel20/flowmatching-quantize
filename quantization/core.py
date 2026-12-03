"""Weight quantizers (RTN with clip search, GPTQ) and the activation quantizer.

Every quantizer here stores unsigned integer codes c in [0, cmax] and decodes w = (c - z) * s.
    asymmetric b bits:  cmax = 2^b - 1, zero point z in [0, cmax] stored per group
    symmetric  b bits:  cmax = 2^b - 2, z = 2^(b-1) - 1 fixed (levels -(2^(b-1)-1) .. 2^(b-1)-1, zero exact)
Weight scales are rounded to FP16 before the codes are chosen, so the fake-quantized FP32 weights equal what the
packed file decodes to, bit for bit. Weights are grouped along the flattened input, weight.reshape(O, -1), which
is the F.unfold ordering for convolutions; group_size None means one group per output channel.
"""
import torch
import torch.nn.functional as F


def code_range(bits, symmetric):
    """(cmax, fixed zero point or None)."""
    if symmetric:
        return 2 ** bits - 2, 2 ** (bits - 1) - 1
    return 2 ** bits - 1, None


def _params(lo, hi, bits, symmetric, fp16_scale=True):
    """Scale (FP16-representable, held in FP32) and zero point (integer-valued FP32) for ranges [lo, hi]."""
    cmax, fixed = code_range(bits, symmetric)
    if symmetric:
        scale = torch.maximum(lo.abs(), hi.abs()) / fixed
    else:
        lo, hi = lo.clamp(max=0), hi.clamp(min=0)          # zero stays exactly representable
        scale = (hi - lo) / cmax
    scale = scale.clamp_min(1e-7)
    if fp16_scale:
        scale = scale.half().float()
    if symmetric:
        zero = torch.full_like(scale, float(fixed))
    else:
        zero = (-lo / scale).round().clamp(0, cmax)
    return scale, zero


def encode(w, scale, zero, cmax):
    return (torch.round(w / scale) + zero).clamp(0, cmax)


def decode(codes, scale, zero):
    return (codes - zero) * scale


def fit_groups(g, bits, symmetric, clip='mse', grid=20, clip_min=0.5):
    """Per-row quantization parameters for rows g [N, n]. clip='mse' shrinks the range by the factor in
    linspace(clip_min, 1, grid) that minimizes the row's squared rounding error."""
    lo, hi = g.amin(1), g.amax(1)
    cmax, _ = code_range(bits, symmetric)
    best_s, best_z = _params(lo, hi, bits, symmetric)
    if clip == 'max':
        return best_s, best_z
    err = ((decode(encode(g, best_s[:, None], best_z[:, None], cmax), best_s[:, None], best_z[:, None]) - g) ** 2).sum(1)
    for a in torch.linspace(clip_min, 1.0, grid)[:-1].tolist():
        s, z = _params(a * lo, a * hi, bits, symmetric)
        e = ((decode(encode(g, s[:, None], z[:, None], cmax), s[:, None], z[:, None]) - g) ** 2).sum(1)
        better = e < err
        best_s, best_z, err = torch.where(better, s, best_s), torch.where(better, z, best_z), torch.where(better, e, err)
    return best_s, best_z


def group_size_for(cols, group_size):
    g = cols if group_size is None else min(group_size, cols)
    if cols % g:
        raise ValueError(f'fan-in {cols} is not a multiple of group size {g}')
    return g


def rtn(w2d, cfg):
    """Round to nearest. w2d [O, K] -> (codes uint8 [O, K], scale [O, G] FP16, zero [O, G] uint8, decoded FP32)."""
    o, k = w2d.shape
    g = group_size_for(k, cfg.group_size)
    cmax, _ = code_range(cfg.weight_bits, cfg.weight_symmetric)
    rows = w2d.float().reshape(o * (k // g), g)
    s, z = fit_groups(rows, cfg.weight_bits, cfg.weight_symmetric, cfg.weight_clip, cfg.clip_grid, cfg.clip_min)
    codes = encode(rows, s[:, None], z[:, None], cmax)
    deq = decode(codes, s[:, None], z[:, None])
    return pack_result(codes.reshape(o, k), s.reshape(o, -1), z.reshape(o, -1), deq.reshape(o, k))


def pack_result(codes, scale, zero, deq):
    return {'codes': codes.to(torch.uint8), 'scale': scale.half(), 'zero': zero.to(torch.uint8), 'weight': deq.float()}


def gptq(w2d, H, cfg):
    """GPTQ (Frantar et al., arXiv 2210.17323) on w2d [O, K] with input second moment H [K, K].

    Group parameters are fitted when the sweep reaches the first column of each group, on the weights as updated
    by the error feedback so far (the reference implementation's behaviour). With act_order the columns are
    processed in order of decreasing diag(H) and the groups are fitted up front on the original weights ("static
    groups"), so every group still covers contiguous input columns and the packed layout is unchanged.
    """
    o, k = w2d.shape
    g = group_size_for(k, cfg.group_size)
    bits, sym = cfg.weight_bits, cfg.weight_symmetric
    cmax, _ = code_range(bits, sym)
    fit = lambda rows: fit_groups(rows, bits, sym, cfg.weight_clip, cfg.clip_grid, cfg.clip_min)
    W = w2d.clone().double()
    H = H.clone().double()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    ngroups = k // g
    scale = torch.zeros(o, ngroups, dtype=torch.float32, device=W.device)
    zero = torch.zeros_like(scale)
    static = cfg.gptq_act_order or g == k
    if static:
        for j in range(ngroups):
            scale[:, j], zero[:, j] = fit(W[:, j * g:(j + 1) * g].float())
    perm = torch.argsort(torch.diag(H), descending=True) if cfg.gptq_act_order else torch.arange(k, device=W.device)
    W, H = W[:, perm], H[perm][:, perm]
    H += cfg.gptq_damp * torch.mean(torch.diag(H)) * torch.eye(k, dtype=H.dtype, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros(o, k, dtype=torch.float32, device=W.device)
    deq = torch.zeros_like(codes)
    block = cfg.gptq_block if static else max(g, (cfg.gptq_block // g) * g)   # dynamic groups never straddle blocks
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = int(perm[i1 + i])
            j = col // g
            if not static and col % g == 0:
                scale[:, j], zero[:, j] = fit(W1[:, i:i + g].float())
            w = W1[:, i]
            s, z = scale[:, j].double(), zero[:, j].double()
            c = encode(w, s, z, cmax)
            q = decode(c.float(), scale[:, j], zero[:, j]).double()   # decode in FP32, exactly as the file does
            codes[:, col], deq[:, col] = c.float(), q.float()
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return pack_result(codes, scale, zero, deq)


class Bin:
    """Shared time-bin index, set by the model wrapper from the t of each velocity call."""

    def __init__(self, bins):
        self.bins, self.index, self.t = bins, 0, None

    def set(self, t):
        self.t = float(t)
        self.index = max(0, min(int(self.t * self.bins + 1e-12), self.bins - 1))


class ActQuant(torch.nn.Module):
    """Uniform fake quantization of a layer input with one (scale, zero) per time bin and straight-through
    gradients: x + (q(x) - x).detach(), so d/dx is the identity everywhere (clipped values included)."""

    def __init__(self, bits, symmetric, bins, timer, reservoir=2048, generator=None):
        super().__init__()
        self.bits, self.symmetric, self.timer, self.reservoir = bits, symmetric, timer, reservoir
        self.generator = generator          # seeded, so calibration is reproducible
        self.cmax = code_range(bits, symmetric)[0]
        self.register_buffer('scale', torch.zeros(bins))
        self.register_buffer('zero', torch.zeros(bins))
        self.mode = 'quant'
        self.samples = [[] for _ in range(bins)]
        self.lo = [float('inf')] * bins
        self.hi = [float('-inf')] * bins

    def forward(self, x):
        if self.timer.t is not None:
            nbins = self.scale.numel()
            j = max(0, min(int(self.timer.t * nbins + 1e-12), nbins - 1))
        else:
            j = self.timer.index
        if self.mode == 'observe':
            flat = x.detach().flatten()
            self.lo[j], self.hi[j] = min(self.lo[j], float(flat.min())), max(self.hi[j], float(flat.max()))
            idx = torch.randint(flat.numel(), (min(self.reservoir, flat.numel()),), device=flat.device,
                                generator=self.generator)
            self.samples[j].append(flat[idx].float())
            return x
        if self.mode == 'off':
            return x
        s, z = self.scale[j], self.zero[j]
        if float(s) <= 0:
            raise RuntimeError('Activation ranges are not calibrated')
        q = decode(encode(x, s, z, self.cmax), s, z)
        return x + (q - x).detach()

    @torch.no_grad()
    def finish(self, method='mse', percentile=99.99, grid=17):
        """Turn the observed values into (scale, zero) per bin and switch to quantizing."""
        stats = []
        for j, chunks in enumerate(self.samples):
            if not chunks:
                raise RuntimeError(f'time bin {j} was never observed')
            v = torch.cat(chunks)
            lo, hi = torch.tensor(self.lo[j], device=v.device), torch.tensor(self.hi[j], device=v.device)
            if method == 'percentile':
                lo, hi = _quantile(v, 1 - percentile / 100), _quantile(v, percentile / 100)
            elif method == 'mse':
                lo, hi = self._mse_range(v, lo, hi, grid)
            s, z = _params(lo.reshape(1), hi.reshape(1), self.bits, self.symmetric, fp16_scale=(self.bits <= 8))
            self.scale[j], self.zero[j] = s[0], z[0]
            q = decode(encode(v, s[0], z[0], self.cmax), s[0], z[0])
            step, zp = float(s[0]), float(z[0])
            top, bottom = (self.cmax - zp) * step, -zp * step
            clipped = float(((v < bottom - step / 2) | (v > top + step / 2)).float().mean())
            stats.append({'min': self.lo[j], 'max': self.hi[j], 'lo': bottom, 'hi': top, 'scale': step,
                          'zero': zp, 'clipped_fraction': clipped,
                          'sqnr_db': float(10 * torch.log10((v ** 2).mean() / ((q - v) ** 2).mean().clamp_min(1e-30)))})
        self.samples = [[] for _ in self.samples]
        self.mode = 'quant'
        return stats

    def _mse_range(self, v, lo, hi, grid):
        fractions = torch.linspace(0.2, 1.0, grid, device=v.device)
        if self.symmetric:
            pairs = [(f * lo, f * hi) for f in fractions]
        else:
            pairs = [(a * lo, b * hi) for a in fractions for b in fractions]
        best, err = (lo, hi), float('inf')
        for a, b in pairs:
            s, z = _params(a.reshape(1), b.reshape(1), self.bits, self.symmetric, fp16_scale=(self.bits <= 8))
            e = float(((decode(encode(v, s[0], z[0], self.cmax), s[0], z[0]) - v) ** 2).mean())
            if e < err:
                best, err = (a, b), e
        return best


def _quantile(v, q):
    if v.numel() > 8_000_000:
        v = v[torch.randperm(v.numel(), device=v.device)[:8_000_000]]
    return torch.quantile(v.float(), q)


def unfold_input(module, x):
    """Inputs as columns [K, N] in the weight's flattened-input order (the GPTQ Hessian's samples)."""
    if isinstance(module, torch.nn.Conv2d):
        cols = F.unfold(x, module.kernel_size, module.dilation, module.padding, module.stride)  # [B, K, L]
        return cols.transpose(0, 1).reshape(cols.shape[1], -1)
    if isinstance(module, torch.nn.Conv1d):
        if module.kernel_size != (1,):
            raise ValueError('only 1x1 Conv1d is supported')
        return x.transpose(0, 1).reshape(x.shape[1], -1)
    return x.reshape(-1, x.shape[-1]).T
