import math
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence

from indextts.s2mel.modules.flow_matching import CFM


def load_cfm(model_dir: Path, device: str):
    config = OmegaConf.load(model_dir / "config.yaml")
    model = CFM(config.s2mel)
    weights = torch.load(model_dir / config.s2mel_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights["net"]["cfm"], strict=True)
    model = model.to(device)
    model.train()
    model.estimator.setup_caches(max_batch_size=1, max_seq_length=config.s2mel.DiT.block_size)
    return model


def build_pairs(samples: list[dict]) -> list[tuple[dict, dict]]:
    order = torch.randperm(len(samples)).tolist()
    return [(samples[index], samples[order[(position + 1) % len(order)]]) for position, index in enumerate(order)]


def collate_cfm(pairs: list[tuple[dict, dict]], device: str, model) -> dict:
    references, semantics, styles, prompt_lengths = [], [], [], []
    for prompt, target in pairs:
        prompt_length = min(prompt["mel"].size(1), math.ceil(15 * 22050 / 256))
        mel = torch.cat((prompt["mel"][:, :prompt_length], target["mel"]), dim=1)
        if mel.size(1) > model.estimator.input_pos.numel():
            raise ValueError("CFM 训练样本超过模型长度，请先切分训练录音")
        references.append(mel.transpose(0, 1))
        semantics.append(torch.cat((prompt["mu_prompt"][:prompt_length], target["mu_target"]), dim=0))
        styles.append(prompt["style"])
        prompt_lengths.append(prompt_length)
    return {
        "mel": pad_sequence(references, batch_first=True).transpose(1, 2).to(device),
        "mu": pad_sequence(semantics, batch_first=True).to(device),
        "style": torch.stack(styles).to(device),
        "lengths": torch.tensor([len(item) for item in references], device=device),
        "prompt_lengths": torch.tensor(prompt_lengths, device=device),
    }


def cfm_loss(model, batch: dict):
    base = model.get_base_model()
    target = batch["mel"]
    time = torch.rand(target.size(0), 1, 1, device=target.device)
    noise = torch.randn_like(target)
    trajectory = (1 - (1 - base.sigma_min) * time) * noise + time * target
    velocity = target - (1 - base.sigma_min) * noise
    positions = torch.arange(target.size(2), device=target.device).unsqueeze(0)
    prompt_mask = positions < batch["prompt_lengths"].unsqueeze(1)
    target_mask = (positions < batch["lengths"].unsqueeze(1)) & ~prompt_mask
    prompt = target * prompt_mask.unsqueeze(1)
    trajectory = trajectory.masked_fill(prompt_mask.unsqueeze(1), 0)
    mu = batch["mu"]
    if base.zero_prompt_speech_token:
        mu = mu.masked_fill(prompt_mask.unsqueeze(2), 0)
    predicted = base.estimator(trajectory, prompt, batch["lengths"], time.flatten(), batch["style"], mu)
    return base.criterion(predicted.transpose(1, 2)[target_mask], velocity.transpose(1, 2)[target_mask])
