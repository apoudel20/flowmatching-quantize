"""Pretrained torchcfm CIFAR-10 flow-matching UNet (github.com/atong01/conditional-flow-matching, release 1.0.4).

Checkpoints: cfm_cifar10_weights_step_400000.pt (independent coupling), otcfm_... (minibatch OT coupling); the EMA
weights are used. Time runs from 0 (noise) to 1 (data); images are in [-1, 1].
"""
import torch

SHAPE = (3, 32, 32)


def load_unet(checkpoint, device):
    from torchcfm.models.unet.unet import UNetModelWrapper
    net = UNetModelWrapper(dim=SHAPE, num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2], num_heads=4,
                           num_head_channels=64, attention_resolutions='16', dropout=0.1)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['ema_model']
    net.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    return net.to(device).eval().requires_grad_(False)


def velocity(net):
    """The interface the corrections use: velocity(x, t) with one float t in [0, 1] for the whole batch."""
    def call(x, t):
        return net(torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), x)
    return call


def to_uint8(x):
    """[-1, 1] float images [N, 3, H, W] -> uint8 [N, H, W, 3]; the common post-processing of every condition."""
    return (x.clamp(-1, 1) * 127.5 + 127.5).round().to(torch.uint8).permute(0, 2, 3, 1)
