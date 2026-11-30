DIFFUSERS_DEFAULT_PIPELINE_PATHS = {}  # filled in by the test (points at a local folder)


def infer_diffusers_model_type(checkpoint):
    if any(k.endswith("blocks.0.qkv.weight") for k in checkpoint):
        return "qmodel"
    return "v1"
