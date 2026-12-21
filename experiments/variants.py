"""Additional Table 1 conditions and the first-bank objective comparison."""
from argparse import Namespace
from pathlib import Path

import torch

from corrections import affine, fitting, mechanism, sampling, state, study
from corrections.standins import evaluation, torchcfm_cifar as tc

SKIPS = tuple(f"output_blocks.{i}.0.skip_connection" for i in (9, 10, 11))


def variants():
    return {
        "skip3_tbins4": {"layer_overrides": {k: {"act_time_bins": 4} for k in SKIPS}},
        "all_tbins4": {"act_time_bins": 4},
        "skip3_act_fp": {"layer_overrides": {k: {"act_bits": None} for k in SKIPS}},
        "static_percentile_all": {"act_range": "percentile"},
    }


# Only the selected fits are sampled. Each range configuration gets its own calibration.
TABLES = {
    "Q": {"band_debias": "band_debias", "band_step_onpolicy": "band_step_onpolicy",
          "state_step_onpolicy": "state_step_onpolicy"},
    "skip3_tbins4": {"skip3_tbins4+band_debias": "band_debias"},
    "static_percentile_all": {"pct+state_step_onpolicy": "state_step_onpolicy"},
}
# label, warm start, update count, spectral weight
OBJECTIVES = (("traj_mse_from_debias", True, 50, 0.0),
              ("traj_spec_w002_cold", False, 80, 0.02),
              ("traj_spec_w010_cold", False, 80, 0.10))


def objective_fits(model, folder):
    cfg = model.cfg
    train = sampling.noise_bank(cfg["calibration"], tc.SHAPE, 1000)
    valid = sampling.noise_bank(cfg["traj_screen"], tc.SHAPE, 2000)
    target = model.sample(model.v_fp, train)
    validation = (valid, model.sample(model.v_fp, valid))
    inverse = model.corrections(0)["Q-step-debias"]
    for name, warm, count, weight in OBJECTIVES:
        steps = min(cfg["traj_updates"], count)
        correction, log = fitting.fit_traj(
            model.v_q, train, target, cfg["steps"], bins=cfg["bins"], init=inverse if warm else None,
            updates=steps, batch=cfg["fit_batch"], lr=cfg["traj_lr"], seed=0, device=model.device,
            validation=validation, evaluate_every=max(1, steps // 10),
            loss="spectral_energy" if weight else "mse", spectral_weight=weight)
        affine.save(correction, folder / f"{name}.pt", log)
        yield name, correction


def sample(model, noise, reference, correction, path):
    cfg = model.cfg
    if correction is not None:
        correction = correction.to(model.device)
    if isinstance(correction, state.StateBandAffine):
        images = state.sample_state(model.v_q, noise, cfg["steps"], cfg["batch"], model.device, correction)
    else:
        images = model.sample(model.v_q, noise, correction)
    if not torch.isfinite(images).all():
        raise ValueError(f"Non-finite images in {path}")
    evaluation.save_pngs(tc.to_uint8(images), path)
    return {"endpoint_mse": float((images - reference).square().mean()),
            "correction_bytes": 4 * mechanism.scalars(correction) if correction is not None else 0}


def generate(out: Path, device: str, banks: int):
    """Append independent variant records without overwriting the six original conditions."""
    model = study.Study(Namespace(out=out, device=device))
    cfg = model.cfg
    base_size = study.read(out / "quantizer_manifest.json")["totals"]["theoretical_bytes"]
    for bank in range(banks):
        folder = out / "samples" / f"bank{bank}"
        record = folder / "variants.json"
        rows = study.read(record) if record.exists() else {}
        noise = sampling.noise_bank(cfg["evaluation"], tc.SHAPE, 3000 + bank)
        reference = None
        for name, changes in {"Q": {}, **variants()}.items():
            tables = TABLES.get(name, {})
            extras = [name] if changes else []
            objectives = [key for key, *_ in OBJECTIVES] if bank == 0 and name == "Q" else []
            if all(key in rows for key in [*extras, *tables, *objectives]):
                continue
            if reference is None:
                reference = model.sample(model.v_fp, noise)
            model.out = out if name == "Q" else out / "variants" / name
            model.out.mkdir(parents=True, exist_ok=True)
            model.cfg = dict(cfg, quant_config={**cfg["quant_config"], **changes})
            if changes:
                study.write(model.out / "config.json", model.cfg)
            model.quantized()
            size = study.read(model.out / "quantizer_manifest.json")["totals"]["theoretical_bytes"]
            work = model.out / "tables" / f"bank{bank}"
            work.mkdir(parents=True, exist_ok=True)
            fits = mechanism.calibrate(model, cfg, tables.values(), work, bank) if tables else {}
            runs = [(key, None) for key in extras] + [(key, fits[fit]) for key, fit in tables.items()]
            if objectives:
                runs.extend(objective_fits(model, work))
            for label, correction in runs:
                if label in rows:
                    continue
                row = sample(model, noise, reference, correction, folder / label)
                row["model_bytes_delta"] = size - base_size
                rows[label] = row
                study.write(record, rows)
                print(f"Bank {bank}: {label}", row, flush=True)
