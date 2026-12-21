"""Regenerate plots from the recorded tables. No model files or network required."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, TEAL, ORANGE, GRAY = "#2166ad", "#007a69", "#c35621", "#627185"


def read_tables():
    tables = []
    reading = False
    for line in (HERE / "RESULTS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("|---"):
            tables.append([])
            reading = True
        elif not line.startswith("|"):
            reading = False
        elif reading:
            row = [s.strip() for s in line.strip("|").split("|")]
            if row[0].startswith("`"):
                row[0] = row[0].split("`")[1]
            tables[-1].append(row)
    main, objective, sweep = tables
    return {r[0]: r for r in main}, {r[0]: r for r in objective}, sweep


def bars(ax, names, estimates, colors, title):
    ax.barh(names, estimates, color=colors, height=0.62)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", pad=12, fontsize=12, weight="bold")
    ax.set_xlim(0, max(estimates) * 1.22)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e7ecf2")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    for i, value in enumerate(estimates):
        ax.text(value + max(estimates) * .025, i, f"{value:.2f}", va="center", fontsize=10)


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def comparison(main, out):
    methods = [
        ("Q", "Uncorrected", ORANGE),
        ("Q-traj", "Trajectory fit", GRAY),
        ("Q-step", "Step fit", GRAY),
        ("Q-step-debias", "Inverse fit", BLUE),
        ("band_debias", "Band table", BLUE),
        ("skip3_tbins4", "Three layers", TEAL),
        ("skip3_tbins4+band_debias", "Three layers + bands", TEAL),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, column, title in zip(axes, (2, 5), ("KID to real images × 1,000", "KID to full precision × 1,000")):
        values = [float(main[key][column].split()[0]) for key, _, _ in methods]
        bars(ax, [m[1] for m in methods], values, [m[2] for m in methods], title)
    save(fig, out / "comparison.png")


def objectives(table, out):
    names = ["Step fit", "Inverse fit", "Pixel fit", "Pixel fit from inverse",
             "Spectral (0.02)", "Spectral (0.10)"]
    keys = ["Q-step", "Q-step-debias", "Q-traj", "traj_mse_from_debias",
            "traj_spec_w002_cold", "traj_spec_w010_cold"]
    colors = [GRAY, BLUE, GRAY, ORANGE, TEAL, TEAL]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    bars(axes[0], names, [float(table[k][4].split()[0]) for k in keys], colors, "KID to real images × 1,000")
    bars(axes[1], names, [float(table[k][8]) * 1000 for k in keys], colors, "Pixel MSE × 1,000")
    save(fig, out / "objectives.png")


def precision(sweep, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), layout="constrained")
    for ax, idx, fixed, title in zip(axes, (0, 1), ("8", "4"), ("Weight bits at A8", "Activation bits at W4")):
        rows = [r for r in sweep if r[1 - idx] == fixed]
        bars(ax, [r[idx] for r in rows], [float(r[2]) for r in rows],
             [ORANGE if r[:2] == ["4", "8"] else BLUE for r in rows], title)
        ax.set_xlabel("KID × 1,000")
    save(fig, out / "precision.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    records, fits, sweep = read_tables()
    comparison(records, out)
    objectives(fits, out)
    precision(sweep, out)


if __name__ == "__main__":
    main()
