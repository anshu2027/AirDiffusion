from sf_models import convert_original

SINGLE_FILE_LOADABLE_CLASSES = {
    "QModelTransformer": {"checkpoint_mapping_fn": convert_original, "default_subfolder": "transformer"},
}


def _get_single_file_loadable_mapping_class(cls):
    import diffusers

    for name in SINGLE_FILE_LOADABLE_CLASSES:
        if issubclass(cls, getattr(diffusers, name)):
            return name
    return None
