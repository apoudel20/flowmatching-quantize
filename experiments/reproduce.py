"""Reproduce the CIFAR-10 table using the same noise IDs across all methods."""
import argparse
from pathlib import Path
import subprocess
import sys

from .prepare import SHA256

CONFIG = Path(__file__).resolve().parents[1] / "quantization/configs/w4a8.json"


def init(data, out, device, smoke=False):
    from corrections import study

    checkpoint = data / "checkpoint.pt"
    real = data / "real_test_32"
    if not checkpoint.exists() or len(list(real.glob("*.png"))) != 10000:
        raise ValueError("Missing inputs. Run python -m experiments.prepare first.")
    if study.sha256(checkpoint) != SHA256:
        raise ValueError("Unexpected checkpoint. Use the TorchCFM I-CFM EMA release.")
    config = study.read(CONFIG)
    if smoke:
        config.update(calib_samples=2, calib_batch=2, calib_steps=4)
    path = out / "quantizer.json"
    if path.exists() and study.read(path) != config:
        raise ValueError("Different calibration configuration. Choose a fresh --out.")
    study.write(path, config)
    settings = dict(steps=50, calibration=1024, validation=1024, evaluation=5000,
                    batch=128, fit_batch=32, traj_updates=200, traj_screen=256, bootstrap=500)
    if smoke:
        settings = dict(steps=4, calibration=2, validation=2, evaluation=2,
                        batch=2, fit_batch=2, traj_updates=1, traj_screen=2, bootstrap=2)
    command = [sys.executable, "-m", "corrections.study", "init", "--out", str(out),
               "--device", device, "--checkpoint", str(checkpoint), "--real", str(real),
               "--quantizer", "team", "--quant-config", str(path), "--no-traj-warm"]
    for key, value in settings.items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "core", "full"])
    parser.add_argument("--data", type=Path, default=Path("runs/data"))
    parser.add_argument("--out", type=Path, help="Default: runs/<mode>")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--banks", type=int, choices=(1, 2, 3))
    parser.add_argument("--samples-only", action="store_true", help="Defer Inception evaluation")
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    out = args.out or Path("runs") / args.mode
    device = args.device or ("cpu" if smoke else "cuda")
    banks = args.banks or (1 if smoke else 3)
    from corrections import study

    if smoke and banks != 1:
        parser.error("The smoke test uses one bank.")
    plan = {"mode": args.mode, "banks": banks, "device": device}
    manifest = out / "experiment.json"
    if out.exists() and any(out.iterdir()) and (not manifest.exists() or study.read(manifest) != plan):
        parser.error("The output folder belongs to another experiment. Choose a fresh --out.")
    study.write(manifest, plan)
    init(args.data, out, device, smoke)
    for bank in range(banks):
        job = argparse.Namespace(out=out, fit=bank, bank=bank, device=device)
        study.fit(job)
        study.generate(job)
    if args.mode == "full":
        from .variants import generate
        generate(out, device, banks)
    if smoke:
        print("Smoke test complete. Inspect", out / "samples/bank0/generate.json")
    elif not args.samples_only:
        study.evaluate(job)


if __name__ == "__main__":
    main()
