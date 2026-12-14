from pathlib import Path

import modal

cache_vol = modal.Volume.from_name(
    "b200-zero-triton-icfm-nvfp4-cache", create_if_missing=True
)

base_cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04", add_python="3.13"
    )
    .env(
        {
            "CUTE_DSL_CACHE_DIR": "/cache/cutedsl",
            "TORCH_EXTENSIONS_DIR": "/cache/torch_extensions",
            "HF_HOME": "/cache/huggingface",
            "CUDA_HOME": "/usr/local/cuda",
        }
    )
    .pip_install(
        "ninja",
        "torch>=2.10.0",
        "torchvision",
        "nvidia-cutlass-dsl>=4.7.0",
        "torch-fidelity",
        "tqdm",
    )
    .pip_install(
        "torch>=2.12", "beartype", "einops", "jaxtyping", "pydantic>=2", "pyyaml"
    )
    .env({"PYTHONPATH": "/opt/eff-flows", "MAX_JOBS": "2"})
)

piccolo_base_image = (
    base_cuda_image.apt_install("git")
    .pip_install(
        "clean-fid==0.1.35", "scipy<1.18", "wandb", "huggingface_hub", "matplotlib"
    )
    .run_commands(
        "git clone https://github.com/antonioagostino/piccolo-flow-matching.git /opt/piccolo",
        "git -C /opt/piccolo checkout --detach 12b7fd541bda0b3a409be764ba88a1b622a5735a",
    )
    .env(
        {
            "PYTHONPATH": "/opt/piccolo:/opt/eff-flows",
            "TORCH_HOME": "/cache/torch_hub",
            "TORCHINDUCTOR_CACHE_DIR": "/cache/torchinductor",
        }
    )
    .pip_install("torchdiffeq==0.2.5")
)


def mount_source(image: modal.Image) -> modal.Image:
    return image.add_local_dir(
        Path(__file__).with_name("src"), "/opt/eff-flows"
    ).add_local_file(Path(__file__), "/opt/eff-flows/modal_images.py")


piccolo_image = mount_source(piccolo_base_image)
piccolo_quant_image = mount_source(
    piccolo_base_image.env(
        {"FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer"}
    ).pip_install("torchao==0.18.0", "flashinfer-python==0.7.7")
)
