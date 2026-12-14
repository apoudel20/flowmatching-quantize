from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from src.evaluate import load_ema_weights
from src.flow import FlowMatchingModel
from src.train import load_training_config

from eff_flows.evaluation.piccolo_schema import HubCheckpoint


def load_piccolo(
    source: Path, weights: HubCheckpoint, device: torch.device
) -> FlowMatchingModel:
    checkpoint = Path(
        hf_hub_download(weights.repo_id, weights.filename, revision=weights.revision)
    )
    training = load_training_config(source / "configs/runs/long_dit.yaml")
    model = FlowMatchingModel(
        backbone=training["backbone"],
        backbone_config_file=source / training["backbone_config"],
        embedding_dim=training["embedding_dim"],
        num_classes=10,
        device=device,
    )
    load_ema_weights(model, checkpoint, device)
    return model.eval()
