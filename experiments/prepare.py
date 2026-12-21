"""Prepare the exact independent-coupling checkpoint and CIFAR-10 test images."""
import argparse
from pathlib import Path
import subprocess
import sys

BASELINE = Path(__file__).resolve().parents[1] / "benchmarks/unet_cifar10_fp/baseline.py"
SHA256 = "1a1b172d8c2101853d80173f912f3a37abda840fcf4695d4b4a08332b6f2d223"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/data"))
    parser.add_argument("--checkpoint", type=Path, help="Local TorchCFM checkpoint instead of download")
    parser.add_argument("--real-dir", type=Path, help="Local directory of 10,000 CIFAR-10 test PNGs")
    args = parser.parse_args()
    command = [sys.executable, str(BASELINE), "--workdir", str(args.data)]
    subprocess.run(command + ["init", "--checkpoint-sha256", SHA256], check=True)
    inputs = []
    if args.checkpoint:
        inputs.extend(["--checkpoint", str(args.checkpoint)])
    if args.real_dir:
        inputs.extend(["--real-dir", str(args.real_dir)])
    subprocess.run(command + ["prepare", *inputs], check=True)


if __name__ == "__main__":
    main()
