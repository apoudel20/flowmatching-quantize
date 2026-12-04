import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FMQ = Path(__file__).resolve().parents[1]
P4B = json.loads((FMQ / 'runs' / 'phase4b_3bank' / 'results.json').read_text(encoding='utf-8'))
P5 = json.loads((FMQ / 'runs' / 'phase5_h4_traj' / 'results.json').read_text(encoding='utf-8'))

OUT_DIRS = [
    FMQ / 'results' / 'figures',
    FMQ.parent / 'qfm-handoff' / 'figures',
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.25,
})


def save(fig, name):
    fig.tight_layout()
    for d in OUT_DIRS:
        fig.savefig(d / name, bbox_inches='tight')
    plt.close(fig)


def fig1_pareto():
    s = P4B['summary_3bank']
    fp_kid, fp_sd = s['FP']['KID_mean'], s['FP']['KID_sd']
    fp_fid = s['FP']['FID_mean']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    groups = [
        ('Host (0 B)', ['Q', 'static_percentile_all'], '#666666', 's'),
        ('Scalar External', ['Q-final', 'Q-step', 'Q-traj', 'Q-step-debias'], '#d95f02', 'o'),
        ('Spectral External', ['band_debias', 'band_step_onpolicy', 'state_step_onpolicy'], '#1b9e77', '^'),
        ('Inside Activation', ['skip3_tbins4', 'all_tbins4'], '#386cb0', 'D'),
        ('Stacked (In + Out)', ['skip3_tbins4+band_debias'], '#7570b3', '*'),
    ]
    offsets = {
        'Q': (6, -3), 'static_percentile_all': (6, 2), 'Q-final': (6, 4),
        'Q-step': (6, -8), 'Q-traj': (6, 4), 'Q-step-debias': (6, -3),
        'band_debias': (-6, 10), 'band_step_onpolicy': (-28, -14), 'state_step_onpolicy': (-24, 9),
        'skip3_tbins4': (-10, -14), 'all_tbins4': (-12, -14), 'skip3_tbins4+band_debias': (7, 5),
    }
    labels = {
        'Q': 'Q (MSE)', 'static_percentile_all': 'Q (pct)', 'Q-final': 'Q-final',
        'Q-step': 'Q-step', 'Q-traj': 'Q-traj', 'Q-step-debias': 'Q-step-debias',
        'band_debias': 'band_debias', 'band_step_onpolicy': 'band_step_onp',
        'state_step_onpolicy': 'state_step_onp', 'skip3_tbins4': 'skip3_tbins4\n(+45 B)',
        'all_tbins4': 'all_tbins4', 'skip3_tbins4+band_debias': 'skip3_tbins4\n+band_debias',
    }

    ax1.axhspan(fp_kid - fp_sd, fp_kid + fp_sd, color='#222222', alpha=0.12)
    ax1.axhline(fp_kid, color='#222222', ls='--', lw=1.2, label='FP (3.71 +/- 0.19)')
    for gname, arms, col, mk in groups:
        xs = [max(0, s[a]['total_extra_bytes_vs_Q']) for a in arms]
        ys = [s[a]['KID_mean'] for a in arms]
        es = [s[a]['KID_sd'] for a in arms]
        ms = 11 if mk == '*' else 6.5
        ax1.errorbar(xs, ys, yerr=es, fmt=mk, color=col, markersize=ms, capsize=3, lw=1.1, label=gname)
        for a, x, y in zip(arms, xs, ys):
            dx, dy = offsets[a]
            ax1.annotate(labels[a], (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=8)
    ax1.set_xscale('symlog', linthresh=20)
    ax1.set_xlim(-5, 14000)
    ax1.set_ylim(1.5, 18.5)
    ax1.set_xlabel('Total Extra Bytes vs Q (symlog)')
    ax1.set_ylabel('KID x 1000 (lower is better)')
    ax1.set_title('A. 3-Bank Quality vs Byte Budget (15,000 imgs/arm)')
    ax1.legend(fontsize=8, loc='upper right', frameon=True)

    # Panel B: FID vs KID_to_FP (zoomed to repaired regime + FP + skip3_act_fp)
    rep_arms = [
        ('skip3_act_fp', '#222222', 'P', 'skip3_act_fp (ref)', (6, -3)),
        ('skip3_tbins4+band_debias', '#7570b3', '*', 'skip3_tbins4+band_debias\n(+381 B)', (7, -4)),
        ('skip3_tbins4', '#386cb0', 'D', 'skip3_tbins4 (+45 B)', (6, 4)),
        ('all_tbins4', '#386cb0', 'd', 'all_tbins4 (+1485 B)', (6, -10)),
        ('band_debias', '#1b9e77', '^', 'band_debias (+336 B)', (-60, 8)),
        ('band_step_onpolicy', '#1b9e77', 'v', 'band_step_onp (+4.2 KB)', (-70, -14)),
        ('state_step_onpolicy', '#1b9e77', '<', 'state_step_onp (+7.2 KB)', (-60, 8)),
        ('pct+state_step_onpolicy', '#e7298a', 'X', 'pct+state_step_onp', (-50, -14)),
    ]
    ax2.axhline(fp_fid, color='#222222', ls='--', lw=1.2, label=f'FP FID ({fp_fid:.2f})')
    ax2.axvline(0.0, color='#222222', ls=':', lw=0.9)
    for arm, col, mk, lbl, (dx, dy) in rep_arms:
        x = s[arm]['KID_vs_FP_mean']
        xe = s[arm]['KID_vs_FP_sd']
        y = s[arm]['FID_mean']
        ye = s[arm]['FID_sd']
        ms = 12 if mk == '*' else 7
        ax2.errorbar([x], [y], xerr=[xe], yerr=[ye], fmt=mk, color=col, markersize=ms, capsize=3, lw=1.1)
        ax2.annotate(lbl, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=8)
    ax2.set_xlim(-0.2, 6.2)
    ax2.set_ylim(12.2, 16.3)
    ax2.set_xlabel('KID to FP x 1000 (paired faithfulness, lower is better)')
    ax2.set_ylabel('FID vs Real CIFAR-10 (lower is better)')
    ax2.set_title('B. Faithfulness vs Realism: Stacking Eliminates Residual Drift')
    ax2.legend(fontsize=8, loc='lower right', frameon=True)

    save(fig, 'fig1_pareto_bytes_kid_fid.png')


def fig2_h4():
    arms = P5['arms']
    coeffs = P5['coefficients']
    fp_kid = arms['FP']['KID_unbiased_x1000']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    order = [
        ('Q', 'Q (uncorrected)', '#666666'),
        ('traj_mse_from_debias', 'Q-traj MSE\n(from debias, 50 upd)', '#e41a1c'),
        ('Q-traj', 'Q-traj MSE\n(cold, 200 upd)', '#d95f02'),
        ('Q-step', 'Q-step (LS)', '#ff7f00'),
        ('Q-step-debias', 'Q-step-debias', '#377eb8'),
        ('traj_spec_w010_cold', 'Q-traj Spectral\n(w=0.10, cold, 80 upd)', '#4daf4a'),
        ('traj_spec_w002_cold', 'Q-traj Spectral\n(w=0.02, cold, 80 upd)', '#1b9e77'),
    ]
    y_pos = np.arange(len(order))
    vals = [arms[k]['KID_unbiased_x1000'] for k, _, _ in order]
    lo = [arms[k]['KID_unbiased_x1000'] - arms[k]['KID_unbiased_x1000_interval'][0] for k, _, _ in order]
    hi = [arms[k]['KID_unbiased_x1000_interval'][1] - arms[k]['KID_unbiased_x1000'] for k, _, _ in order]
    cols = [c for _, _, c in order]
    lbls = [l for _, l, _ in order]

    ax1.barh(y_pos, vals, xerr=[lo, hi], color=cols, alpha=0.88, capsize=3, height=0.62)
    ax1.axvline(fp_kid, color='#222222', ls='--', lw=1.2, label=f'FP ({fp_kid:.2f})')
    for i, (k, _, _) in enumerate(order):
        r = arms[k]
        rec_s = f" | {100 * r['recovery']:.1f}% rec" if 'recovery' in r else ''
        ax1.text(r['KID_unbiased_x1000'] + hi[i] + 0.35, i, f"{r['KID_unbiased_x1000']:.2f} (FID {r['FID']:.1f}{rec_s})",
                 va='center', fontsize=8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel('Bank 0 KID x 1000 (95% bootstrap CI)')
    ax1.set_title('A. H4: Pixel MSE Destroys KID; Spectral Loss Recovers 91.3% (96 B)')
    ax1.legend(fontsize=8.5, loc='lower right')

    # Panel B: Channel-mean scale a(bin) across 4 time bins
    bins = np.arange(4)
    bin_labels = ['Bin 0\n[0, 0.25)', 'Bin 1\n[0.25, 0.5)', 'Bin 2\n[0.5, 0.75)', 'Bin 3\n[0.75, 1.0)']
    series = [
        ('Q-step', 'Q-step (LS)', '#ff7f00', 's', '--'),
        ('Q-step-debias', 'Q-step-debias', '#377eb8', 'o', '-'),
        ('Q-traj', 'Q-traj MSE (cold)', '#d95f02', '^', '--'),
        ('traj_mse_from_debias', 'Q-traj MSE (from debias)', '#e41a1c', 'v', '-'),
        ('traj_spec_w002_cold', 'Q-traj Spectral (w=0.02)', '#1b9e77', 'D', '-'),
        ('traj_spec_w010_cold', 'Q-traj Spectral (w=0.10)', '#4daf4a', 'P', ':'),
    ]
    ax2.axhline(1.0, color='#666666', ls=':', lw=1.0)
    for k, lbl, col, mk, ls in series:
        a = np.array(coeffs[k]['a'])
        ax2.plot(bins, a.mean(axis=1), marker=mk, color=col, ls=ls, lw=1.8, markersize=6, label=lbl)
    ax2.annotate('MSE crushes bin-3\nscale to 1.000', xy=(3, 0.9998), xytext=(1.65, 0.975),
                 arrowprops=dict(arrowstyle='->', color='#e41a1c', lw=1.2), fontsize=8, color='#e41a1c')
    ax2.annotate('Spectral loss boosts\nlate-step scale', xy=(3, 1.1231), xytext=(1.55, 1.115),
                 arrowprops=dict(arrowstyle='->', color='#1b9e77', lw=1.2), fontsize=8, color='#1b9e77')
    ax2.set_xticks(bins)
    ax2.set_xticklabels(bin_labels, fontsize=8.5)
    ax2.set_ylim(0.955, 1.145)
    ax2.set_ylabel('Mean Channel Velocity Scale a_j')
    ax2.set_title('B. Mechanism: Learned Per-Bin Velocity Scales (96 B)')
    ax2.legend(fontsize=8, loc='upper left', frameon=True)

    save(fig, 'fig2_roadmap_and_h4.png')


def fig3_beq_sweeps():
    # Measured Bank 0 values from runs/phase4a_sweeps/results.json and runs/phase4b_3bank/results.json
    w_bits = ['W3A8', 'W4A8', 'W5A8', 'W6A8', 'W8A8']
    w_kids = [38.05, 17.21, 15.15, 14.62, 14.52]

    a_bits = ['W4A8', 'W4A10', 'W4A12', 'W4A16', 'W4\nactFP']
    a_kids = [17.21, 2.48, 3.36, 3.43, 3.31]

    fp_b0 = 3.52
    skip3_b0 = 3.10
    band_b0 = 3.44

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    ax1.plot(range(len(w_bits)), w_kids, marker='o', color='#d95f02', lw=2.0, markersize=7, label='Static A8 + W-bit sweep')
    for i, v in enumerate(w_kids):
        ax1.annotate(f'{v:.2f}', (i, v), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8.5)
    ax1.axhline(fp_b0, color='#222222', ls='--', lw=1.1, label=f'FP ({fp_b0:.2f})')
    ax1.axhline(skip3_b0, color='#386cb0', ls='-.', lw=1.3, label=f'W4A8 + skip3_tbins4 (+45 B: {skip3_b0:.2f})')
    ax1.axhline(band_b0, color='#1b9e77', ls=':', lw=1.5, label=f'W4A8 + band_debias (+336 B: {band_b0:.2f})')
    ax1.set_xticks(range(len(w_bits)))
    ax1.set_xticklabels(w_bits)
    ax1.set_ylim(0, 42.5)
    ax1.set_ylabel('Bank 0 KID x 1000 (lower is better)')
    ax1.set_title('A. Weight Sweep at Static A8 Hits Hard Floor (+17.8 MB -> 19.7% rec)')
    ax1.legend(fontsize=8, loc='upper right')

    ax2.plot(range(len(a_bits)), a_kids, marker='s', color='#386cb0', lw=2.0, markersize=7, label='W4 + A-bit sweep')
    for i, v in enumerate(a_kids):
        dy = 7 if i != 1 else -14
        ax2.annotate(f'{v:.2f}', (i, v), xytext=(0, dy), textcoords='offset points', ha='center', fontsize=8.5)
    ax2.axhline(fp_b0, color='#222222', ls='--', lw=1.1, label=f'FP ({fp_b0:.2f})')
    ax2.axhline(skip3_b0, color='#386cb0', ls='-.', lw=1.3, label=f'W4A8 + skip3_tbins4 (+45 B: {skip3_b0:.2f})')
    ax2.axhline(band_b0, color='#1b9e77', ls=':', lw=1.5, label=f'W4A8 + band_debias (+336 B: {band_b0:.2f})')
    ax2.set_xticks(range(len(a_bits)))
    ax2.set_xticklabels(a_bits)
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel('Bank 0 KID x 1000 (lower is better)')
    ax2.set_title('B. Activation Sweep at W4: Tiny Repairs Match A10 on INT8')
    ax2.legend(fontsize=8, loc='upper right')

    save(fig, 'fig3_bit_equivalent_sweeps.png')


def fig4_h2_h3():
    s = P4B['summary_3bank']
    fp_fid = s['FP']['FID_mean']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: H2 fair static host
    h2_arms = [
        ('Q', 'Q\n(static MSE)', '#666666'),
        ('state_step_onpolicy', 'Q (MSE) +\nstate_step_onp', '#1b9e77'),
        ('static_percentile_all', 'Q\n(static pct)', '#999999'),
        ('pct+state_step_onpolicy', 'Q (pct) +\nstate_step_onp', '#e7298a'),
    ]
    xs = np.arange(len(h2_arms))
    ys = [s[k]['KID_mean'] for k, _, _ in h2_arms]
    es = [s[k]['KID_sd'] for k, _, _ in h2_arms]
    cs = [c for _, _, c in h2_arms]
    ax1.bar(xs, ys, yerr=es, color=cs, alpha=0.88, capsize=4, width=0.58)
    ax1.axhline(s['FP']['KID_mean'], color='#222222', ls='--', lw=1.2, label='FP (3.71)')
    for i, (k, _, _) in enumerate(h2_arms):
        ax1.text(i, ys[i] + es[i] + 0.45,
                 f"KID {ys[i]:.2f}\nFID {s[k]['FID_mean']:.1f}\nMSE {s[k]['endpoint_mse_mean']:.4f}",
                 ha='center', va='bottom', fontsize=7.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([l for _, l, _ in h2_arms], fontsize=8.5)
    ax1.set_ylim(0, 21.0)
    ax1.set_ylabel('3-Bank KID x 1000 (lower is better)')
    ax1.set_title('A. H2: Fair Static Host (External Helps Both; MSE Host Wins by 2.35 KID)')
    ax1.legend(fontsize=8.5, loc='upper right')

    # Panel B: H3 stacking on FP faithfulness (KID_to_FP and dFID)
    h3_arms = [
        ('band_debias', 'band_debias\n(+336 B out)'),
        ('skip3_tbins4', 'skip3_tbins4\n(+45 B in)'),
        ('band_step_onpolicy', 'band_step_onp\n(+4.2 KB out)'),
        ('skip3_tbins4+band_debias', 'Stacked\n(+381 B)'),
        ('skip3_act_fp', 'skip3_act_fp\n(FP ref)'),
    ]
    x = np.arange(len(h3_arms))
    w = 0.36
    kfp = [s[k]['KID_vs_FP_mean'] for k, _ in h3_arms]
    kfp_e = [s[k]['KID_vs_FP_sd'] for k, _ in h3_arms]
    dfid = [s[k]['FID_mean'] - fp_fid for k, _ in h3_arms]
    dfid_e = [s[k]['FID_sd'] for k, _ in h3_arms]

    b1 = ax2.bar(x - w / 2, kfp, w, yerr=kfp_e, capsize=3, color='#386cb0', alpha=0.9, label='KID to FP x 1000')
    b2 = ax2.bar(x + w / 2, dfid, w, yerr=dfid_e, capsize=3, color='#7570b3', alpha=0.9, label='FID - FID_FP')
    for rect, v in zip(b1, kfp):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for rect, v in zip(b2, dfid):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f'+{v:.2f}', ha='center', va='bottom', fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in h3_arms], fontsize=8.3)
    ax2.set_ylim(0, 6.2)
    ax2.set_ylabel('Distance from FP (lower is better)')
    ax2.set_title('B. H3: Stacking Cuts KID to FP 4.9x-6.3x and Achieves Best A8 FID')
    ax2.legend(fontsize=8.5, loc='upper right')

    save(fig, 'fig4_host_and_stacking_3bank.png')


if __name__ == '__main__':
    fig1_pareto()
    fig2_h4()
    fig3_beq_sweeps()
    fig4_h2_h3()
    print('Saved 4 figures to:', [str(d) for d in OUT_DIRS])
