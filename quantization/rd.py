"""Per-layer Gaussian rate-distortion diagnostic (CPU-friendly, float64).

This is a Gaussian-source diagnostic, not a lower bound for these deterministic weights. It asks: if a layer's
weight vectors were i.i.d. Gaussian with the empirical covariance, how many bits per weight would an ideal code
need to reach the weight distortion the quantizer actually reached? It does not predict image quality.

For each quantized layer W [O, K] (K = flattened fan-in) with decoded weights Q and error E = Q - W:
    D            mean squared weight error per weight (measured)
    stored       bits per weight in the packed format (codes + scales + zero points)
    entropy      empirical entropy of the layer's codes, bits per weight (what an entropy coder could reach)
    iid          0.5 log2(var(W) / D): a scalar Gaussian source with the layer's variance
    rwf_cols     reverse water-filling over the eigenvalues of the O x O covariance of the K columns
                 (samples = input positions, dimensions = output channels; K >= O for every layer here)
    rwf_rows     the same over the K x K covariance of the O rows (samples = output channels, dimensions = fan-in);
                 the estimate has rank <= O - 1 < K for most layers, so it understates the rate (reported, flagged)
    rwf_output   output-weighted: rows as samples, eigenvalues of H^{1/2} C_W H^{1/2} with C_W the row covariance
                 and H = E[x x^T] of the layer input, distortion tr(E H E^T) / O per row (same rank caveat)
Rates are clipped at zero; distortion is matched per dimension (rwf solves sum_i min(theta, lambda_i) = n D).
"""
import math

import numpy as np
import torch


def reverse_water_filling(eigs, total_distortion):
    """Rate (bits) of a Gaussian vector with covariance eigenvalues eigs at total squared-error distortion."""
    eigs = np.clip(np.asarray(eigs, dtype=np.float64), 0, None)
    if total_distortion >= eigs.sum():
        return 0.0, float('inf')
    lo, hi = 0.0, float(eigs.max())
    for _ in range(200):
        theta = 0.5 * (lo + hi)
        if np.minimum(theta, eigs).sum() > total_distortion:
            hi = theta
        else:
            lo = theta
    theta = 0.5 * (lo + hi)
    pos = eigs > theta
    return float(0.5 * np.log2(eigs[pos] / theta).sum()), theta


def entropy_bits(codes):
    counts = np.bincount(codes.reshape(-1).numpy().astype(np.int64))
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def analyze(fp_net, model, H=None):
    modules = dict(fp_net.named_modules())
    man = {r['layer']: r for r in model.manifest()['layers']}
    rows = []
    for name, layer in model.layers().items():
        if name not in model.packed:
            continue
        W = modules[name].weight.detach().double().cpu()
        o = W.shape[0]
        W = W.reshape(o, -1)
        k = W.shape[1]
        Q = layer.inner.weight.detach().double().cpu().reshape(o, k)
        E = Q - W
        D = float((E ** 2).mean())
        row = {'layer': name, 'kind': man[name]['kind'], 'O': o, 'K': k, 'weights': o * k, 'D': D,
               'weight_var': float(W.var()), 'snr_db': 10 * math.log10(float((W ** 2).mean()) / D),
               'stored_bits': man[name]['bits_per_weight'], 'entropy_bits': entropy_bits(model.packed[name]['codes']),
               'iid_bits': max(0.0, 0.5 * math.log2(float(W.var()) / D))}
        cols = W - W.mean(1, keepdim=True)                          # columns as samples: O-dim vectors
        c_cols = (cols @ cols.T) / k
        r, _ = reverse_water_filling(torch.linalg.eigvalsh(c_cols).numpy(), o * D)
        row['rwf_cols_bits'] = r / o
        rws = W - W.mean(0, keepdim=True)                           # rows as samples: K-dim vectors
        gram = (rws @ rws.T) / o                                    # same nonzero eigenvalues as the K x K covariance
        r, _ = reverse_water_filling(torch.linalg.eigvalsh(gram).numpy(), k * D)
        row['rwf_rows_bits'] = r / k
        row['rows_cov_rank_limited'] = o - 1 < k
        if H is not None and name in H:
            h = H[name].double().cpu()
            weighted = (rws @ h @ rws.T) / o                        # nonzero eigenvalues of H^1/2 C_W H^1/2
            d_h = float(((E @ h) * E).sum()) / o
            r, _ = reverse_water_filling(torch.linalg.eigvalsh(weighted).numpy(), d_h)
            row['rwf_output_bits'] = r / k
            row['output_distortion_per_row'] = d_h
        rows.append(row)
    n = sum(r['weights'] for r in rows)
    avg = lambda key: sum(r[key] * r['weights'] for r in rows if key in r) / sum(r['weights'] for r in rows if key in r)
    totals = {k: avg(k) for k in ('stored_bits', 'entropy_bits', 'iid_bits', 'rwf_cols_bits', 'rwf_rows_bits', 'snr_db')}
    if any('rwf_output_bits' in r for r in rows):
        totals['rwf_output_bits'] = avg('rwf_output_bits')
    totals['gap_stored_minus_rwf_cols'] = totals['stored_bits'] - totals['rwf_cols_bits']
    totals['weights'] = n
    totals['label'] = 'Gaussian-source diagnostic (weight-count-weighted averages, bits per weight); not a universal bound'
    return {'config': model.cfg.to_json(), 'rows': rows, 'totals': totals}
