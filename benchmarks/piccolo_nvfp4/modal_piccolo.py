import json
from pathlib import Path

import modal

from modal_images import cache_vol, piccolo_image, piccolo_quant_image

app = modal.App("cifar10-piccolo-nvfp4", image=piccolo_image)

with piccolo_image.imports():
    import torch
    import yaml

    from eff_flows.evaluation.piccolo_reference import reference_metrics
    from eff_flows.evaluation.piccolo_schema import PiccoloConfig
    from eff_flows.models.piccolo import load_piccolo

with piccolo_quant_image.imports():
    from eff_flows.evaluation.piccolo_benchmark import benchmark_piccolo
    from eff_flows.quantization.flashinfer_nvfp4 import require_native_per_token_nvfp4


def piccolo_cuda_device() -> tuple[torch.device, str]:
    device = torch.device("cuda")
    name = torch.cuda.get_device_name(device)
    print(f"{name} | PyTorch {torch.__version__}", flush=True)
    return device, name.removeprefix("NVIDIA ").lower().replace(" ", "-")


@app.function(gpu="RTX-PRO-6000", cpu=8, timeout=10800, volumes={"/cache": cache_vol})
def reproduce_fid(config_text: str) -> None:
    config = PiccoloConfig.model_validate(yaml.safe_load(config_text))
    reference = config.reference
    device, hardware = piccolo_cuda_device()
    model = load_piccolo(Path("/opt/piccolo"), config.checkpoint, device)
    output = (
        Path("/cache/piccolo/fid_reference")
        / config.checkpoint.revision
        / hardware
        / (
            f"n{reference.num_samples}-steps{reference.steps}"
            f"-w{reference.guidance:g}-batch{reference.batch_size}"
        )
    )
    if reference.solver != "euler":
        output /= reference.solver
    if reference.fid_reference_split == "test":
        output /= "cifar10-test"
    if reference.torch_fidelity is not None:
        output /= "torch-fidelity"
    output.mkdir(parents=True, exist_ok=True)
    seed = reference.seed
    print(f"Piccolo reference FID | seed {seed}", flush=True)
    scores = reference_metrics(
        model,
        reference,
        seed,
        device,
        output / f"seed-{seed}.png",
        torch_fidelity=reference.torch_fidelity,
    )
    summary = {
        "seed": seed,
        "num_samples": reference.num_samples,
        "solver": reference.solver,
        "steps": reference.steps,
        "fid_reference_split": reference.fid_reference_split,
        **scores,
        "checkpoint": config.checkpoint.model_dump(),
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "reported_fid": reference.reported_fid,
        "reported_fid_std": reference.reported_fid_std,
        "reported_fid_reference_split": "train",
    }
    (output / f"seed-{seed}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    cache_vol.commit()


@app.function(
    image=piccolo_quant_image,
    gpu="RTX-PRO-6000",
    cpu=8,
    timeout=5400,
    volumes={"/cache": cache_vol},
)
def run_quantized_piccolo(config_text: str) -> None:
    config = PiccoloConfig.model_validate(yaml.safe_load(config_text))
    settings = config.folded_study
    if settings is None:
        raise ValueError("The YAML must include a folded_study section.")
    device, hardware = piccolo_cuda_device()
    if settings.activation_scaling == "per_token":
        require_native_per_token_nvfp4(device)
    model = load_piccolo(Path("/opt/piccolo"), config.checkpoint, device)
    output = (
        Path("/cache/piccolo/nvfp4")
        / config.checkpoint.revision
        / hardware
        / "flashinfer"
        / settings.activation_scaling
        / settings.compute_dtype
        / (settings.compile_mode or "eager")
        / (
            f"n{settings.num_samples}-{settings.solver}{settings.steps}"
            f"-w{settings.guidance:g}-seed{settings.seed}-batch{settings.batch_size}"
        )
    )
    search = settings.activation_search
    if search is not None:
        output /= "folded-mlp" if search.folded_mlp is not None else "activation-search"
        if search.fp8_max_fraction is not None:
            output /= f"fp8-{search.fp8_max_fraction:g}"
    if settings.gemm_backend != "cutlass":
        output /= settings.gemm_backend
    if settings.output_filter_strengths:
        strengths = ",".join(
            str(strength) for strength in settings.output_filter_strengths
        )
        output = output / "output-filter" / strengths
    if not settings.measure_fid:
        output /= "timing"
    if settings.fid_reference_split == "test":
        output /= "cifar10-test"
    if settings.torch_fidelity is not None:
        output /= "torch-fidelity"
    output.mkdir(parents=True, exist_ok=True)
    tactics = Path("/cache/flashinfer") / (
        f"piccolo-{hardware}-cute-per-token.json"
        if settings.activation_scaling == "per_token"
        else f"piccolo-{hardware}-{settings.gemm_backend}.json"
    )
    try:
        benchmark_piccolo(model, settings, output, tactics)
    finally:
        cache_vol.commit()


@app.local_entrypoint()
def main(config: str = "", folded_study: bool = False, gpu: str = "") -> None:
    config_path = (
        Path(config)
        if config
        else Path(__file__).with_name("configs") / "piccolo_rtx_nvfp4.yaml"
    )
    runner = run_quantized_piccolo if folded_study else reproduce_fid
    if gpu:
        runner = runner.with_options(gpu=gpu)
    runner.remote(config_path.read_text())
