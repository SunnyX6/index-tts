from pathlib import Path

from peft import LoraConfig, PeftModel, get_peft_model

TARGETS = {
    "gpt": r"h\.\d+\.attn\.(c_attn|c_proj)",
    "cfm": r"estimator\.transformer\.layers\.\d+\.attention\.(wqkv|wo)",
}


def inject_adapter(model, stage: str, options: dict):
    model.requires_grad_(False)
    config = LoraConfig(
        r=options["loraRank"],
        lora_alpha=options["loraAlpha"],
        lora_dropout=options["loraDropout"],
        target_modules=TARGETS[stage],
        fan_in_fan_out=stage == "gpt",
        bias="none",
    )
    if stage == "gpt":
        model.gpt = get_peft_model(model.gpt, config)
        return model
    return get_peft_model(model, config)


def save_adapter(model, path: Path, stage: str) -> None:
    adapter = model.gpt if stage == "gpt" else model
    adapter.save_pretrained(str(path), safe_serialization=True, save_embedding_layers=False)


def load_adapters(tts, model_dir: Path) -> None:
    tts.gpt.gpt = PeftModel.from_pretrained(tts.gpt.gpt, str(model_dir / "gpt"), is_trainable=False).eval()
    tts.s2mel.models["cfm"] = PeftModel.from_pretrained(
        tts.s2mel.models["cfm"], str(model_dir / "cfm"), is_trainable=False,
    ).eval()
    tts.clear_reference_cache()


def unload_adapters(tts) -> None:
    tts.gpt.gpt = tts.gpt.gpt.unload()
    tts.s2mel.models["cfm"] = tts.s2mel.models["cfm"].unload()
    tts.clear_reference_cache()
