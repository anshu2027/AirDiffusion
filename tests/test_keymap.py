from airdiffusion.keymap import map_keys, normalize_key


def test_exact():
    m, missing, unused = map_keys(["a.weight", "b.bias"], ["a.weight", "b.bias", "extra"])
    assert m == {"a.weight": "a.weight", "b.bias": "b.bias"} and not missing and unused == ["extra"]


def test_qwen25vl_layout_change_by_normalisation():
    # module names in transformers>=4.52 vs keys in the original Qwen2.5-VL checkpoint
    model = [
        "model.visual.patch_embed.proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ]
    ckpt = [
        "visual.patch_embed.proj.weight",
        "visual.blocks.0.attn.qkv.weight",
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]
    m, missing, unused = map_keys(model, ckpt)
    assert not missing and not unused
    assert m["model.language_model.layers.0.mlp.up_proj.weight"] == "model.layers.0.mlp.up_proj.weight"
    assert m["model.visual.blocks.0.attn.qkv.weight"] == "visual.blocks.0.attn.qkv.weight"


def test_v4_regex_mapping():
    regex = {"^visual": "model.visual", r"^model(?!\.(language_model|visual))": "model.language_model"}
    m, missing, _ = map_keys(["model.visual.x.weight", "model.language_model.layers.0.w"], ["visual.x.weight", "model.layers.0.w"], regex_mapping=regex)
    assert not missing and m["model.language_model.layers.0.w"] == "model.layers.0.w"


def test_renamer_is_used_first():
    ren = lambda k: k.replace("old.", "new.")
    m, missing, _ = map_keys(["new.w"], ["old.w"], renamer=ren)
    assert m == {"new.w": "old.w"} and not missing


def test_tied_weights():
    # T5EncoderModel: encoder.embed_tokens is tied to shared, only one stored
    m, missing, _ = map_keys(["shared.weight", "encoder.embed_tokens.weight"], ["shared.weight"], tied_groups=[["shared.weight", "encoder.embed_tokens.weight"]])
    assert not missing and m["encoder.embed_tokens.weight"] == "shared.weight"
    # tie_word_embeddings: lm_head not stored
    m, missing, _ = map_keys(["model.embed_tokens.weight", "lm_head.weight"], ["model.embed_tokens.weight"], tied_groups=[["model.embed_tokens.weight", "lm_head.weight"]])
    assert not missing


def test_ambiguous_normalisation_is_not_guessed():
    m, missing, _ = map_keys(["model.a.w", "language_model.a.w"], ["a.w"])
    assert set(missing) == {"model.a.w", "language_model.a.w"}


def test_normalize():
    assert normalize_key("model.language_model.layers.3.mlp.down_proj.weight") == "layers.3.mlp.down_proj.weight"
    assert normalize_key("text_model.encoder.layers.0.x") == "encoder.layers.0.x"


def test_clip_text_model_prefix_removed_in_new_transformers():
    # transformers v5 CLIPTextModel has no `text_model.` level; FLUX / SD3 checkpoints still do
    model = ["embeddings.token_embedding.weight", "encoder.layers.0.mlp.fc1.weight", "final_layer_norm.weight"]
    ckpt = ["text_model.embeddings.token_embedding.weight", "text_model.encoder.layers.0.mlp.fc1.weight", "text_model.final_layer_norm.weight"]
    m, missing, unused = map_keys(model, ckpt)
    assert not missing and not unused
