from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from api.schemas import TrainStage
from indextts.training.cfm import build_pairs, cfm_loss, collate_cfm, load_cfm
from indextts.training.gpt import collate_gpt, gpt_loss, load_gpt
from indextts.training.lora import inject_adapter, load_adapters, save_adapter, unload_adapters
from indextts.training.train import run_stage


@pytest.fixture
def small_models(tmp_path):
    from indextts.gpt.model_v2 import UnifiedVoice
    from indextts.s2mel.modules.flow_matching import CFM

    config = OmegaConf.create({
        "gpt_checkpoint": "gpt.pth", "s2mel_checkpoint": "s2mel.pth",
        "gpt": {
            "model_dim": 32, "heads": 4, "layers": 1, "max_text_tokens": 16, "max_mel_tokens": 16,
            "number_text_tokens": 100, "number_mel_codes": 20, "start_mel_token": 18, "stop_mel_token": 19,
            "start_text_token": 0, "stop_text_token": 1,
            "emo_condition_module": {"num_blocks": 1, "output_size": 32, "linear_units": 64, "attention_heads": 4, "input_layer": "conv2d2", "perceiver_mult": 2},
        },
        "s2mel": {
            "reg_loss_type": "l1", "dit_type": "DiT", "style_encoder": {"dim": 192},
            "DiT": {
                "hidden_dim": 32, "num_heads": 4, "depth": 1, "block_size": 64,
                "in_channels": 80, "content_type": "discrete", "content_codebook_size": 32,
                "content_dim": 512, "is_causal": False, "final_layer_type": "wavenet",
                "style_condition": True, "class_dropout_prob": 0, "long_skip_connection": True,
            },
            "wavenet": {"hidden_dim": 32, "num_layers": 2, "kernel_size": 5, "dilation_rate": 1, "p_dropout": 0, "style_condition": True},
        },
    })
    OmegaConf.save(config, tmp_path / "config.yaml")
    gpt = UnifiedVoice(**config.gpt, use_accel=False, spk_cond_mode="campplus")
    cfm = CFM(config.s2mel)
    torch.save(gpt.state_dict(), tmp_path / "gpt.pth")
    torch.save({"net": {"cfm": cfm.state_dict()}}, tmp_path / "s2mel.pth")
    return tmp_path


@pytest.fixture
def features():
    return [{
        "text": torch.tensor([2, 3, 4][:index + 2]),
        "language": index,
        "codes": torch.tensor([1, 2, 3, 4][:index + 3]),
        "style": torch.randn(192),
        "emotion": torch.randn(32),
        "mel": torch.randn(80, 8 + index),
        "mu_prompt": torch.randn(8 + index, 512),
        "mu_target": torch.randn(8 + index, 512),
    } for index in range(2)]


@pytest.mark.parametrize("stage", ["gpt", "cfm"])
def test_real_lora_step_and_checkpoint(stage, small_models, features, tmp_path):
    options = TrainStage(numEpochs=1, gradientAccumulationSteps=1, loraRank=2, loraAlpha=4, loraDropout=0).model_dump()
    base = load_gpt(small_models, "cpu") if stage == "gpt" else load_cfm(small_models, "cpu")
    model = inject_adapter(base, stage, options)
    model.train()
    original = {name: value.detach().clone() for name, value in model.named_parameters() if "lora_" not in name}
    if stage == "gpt":
        batch = collate_gpt(features, "cpu", base)
        loss = gpt_loss(model, batch)
    else:
        pairs = build_pairs(features)
        assert all(reference is not target for reference, target in pairs)
        batch = collate_cfm(pairs, "cpu", base)
        loss = cfm_loss(model, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for name, parameter in model.named_parameters() if "lora_B" in name)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.001)
    optimizer.step()
    assert all(torch.equal(original[name], value) for name, value in model.named_parameters() if name in original)
    save_adapter(model, tmp_path / "adapter", stage)
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()


def test_two_stages_reload_and_unload(small_models, features, tmp_path):
    options = TrainStage(numEpochs=1, gradientAccumulationSteps=1, loraRank=2, loraAlpha=4, loraDropout=0).model_dump()
    for stage in ("gpt", "cfm"):
        run_stage(stage, small_models, tmp_path / "model" / stage, "cpu", features, options, lambda: None)
    gpt = load_gpt(small_models, "cpu")
    gpt.post_init_gpt2_config(kv_cache=True)
    cfm = load_cfm(small_models, "cpu")
    original = gpt.gpt.h[0].attn.c_attn.weight.detach().clone()
    cleared = []
    tts = SimpleNamespace(gpt=gpt, s2mel=SimpleNamespace(models=torch.nn.ModuleDict({"cfm": cfm})), clear_reference_cache=lambda: cleared.append(True))
    load_adapters(tts, tmp_path / "model")
    assert hasattr(tts.gpt.gpt.h[0].attn.c_attn, "lora_A")
    assert tts.gpt.gpt.h[0].attn.c_attn is tts.gpt.inference_model.transformer.h[0].attn.c_attn
    assert hasattr(tts.s2mel.models["cfm"].estimator.transformer.layers[0].attention.wqkv, "lora_A")
    unload_adapters(tts)
    assert not hasattr(tts.gpt.gpt.h[0].attn.c_attn, "lora_A")
    assert torch.equal(tts.gpt.gpt.h[0].attn.c_attn.weight, original)
    assert len(cleared) == 2


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cfm_position_cache_device(small_models, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("当前执行环境无法访问 MPS")
    model = load_cfm(small_models, device)
    assert model.estimator.transformer.freqs_cis.device == next(model.parameters()).device
