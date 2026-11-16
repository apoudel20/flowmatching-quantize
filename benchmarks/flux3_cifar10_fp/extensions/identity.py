"""Runnable no-op example; copy this module to implement a future method.

Context contains model_spec, plan, model_lock, workdir, options.
All hooks are optional. They must preserve the adapter's PIL-image output contract.
This module does NOT quantize anything and must not be reported as a low-bit method.
"""


def load_overrides(context):
    # Return injected components before pipeline allocation, for example:
    # return {"transformer": your_quantized_backbone_loaded_from_pinned_weights}
    # Do not change repo/revision/dtype here; edit the model profile for those.
    return {}


def after_load(context, adapter):
    # CPU-side hook before placement/offloading. Typical future implementation:
    # backbone = adapter.get_backbone()
    # adapter.replace_backbone(your_quantizer(backbone, **context["options"]))
    # Return JSON-serializable provenance such as backend, bit widths, and saved calibration hash.
    return {"method": "identity", "quantized": False}


def before_sample(context, adapter, prompt, seed):
    # Reset trajectory-dependent correction state here, including before warmup.
    pass
