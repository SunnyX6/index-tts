from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence

from indextts.gpt.model_v2 import UnifiedVoice


def load_gpt(model_dir: Path, device: str):
    config = OmegaConf.load(model_dir / "config.yaml")
    model = UnifiedVoice(**config.gpt, use_accel=False, spk_cond_mode="campplus")
    weights = torch.load(model_dir / config.gpt_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True)
    model.gpt.wte = model.mel_embedding
    model.gpt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device)


def collate_gpt(samples: list[dict], device: str, model) -> dict:
    texts = [F.pad(item["text"], (1, 1), value=model.stop_text_token) for item in samples]
    for text in texts:
        text[0] = model.start_text_token
    codes = [F.pad(item["codes"], (1, 0), value=model.start_mel_token) for item in samples]
    targets = [F.pad(item["codes"], (0, 1), value=model.stop_mel_token) for item in samples]
    return {
        "texts": pad_sequence(texts, batch_first=True, padding_value=model.stop_text_token).to(device),
        "text_lengths": torch.tensor([len(item) for item in texts], device=device),
        "codes": pad_sequence(codes, batch_first=True, padding_value=model.stop_mel_token).to(device),
        "code_lengths": torch.tensor([len(item) for item in codes], device=device),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-100).to(device),
        "style": torch.stack([item["style"] for item in samples]).to(device),
        "emotion": torch.stack([item["emotion"] for item in samples]).to(device),
        "language": torch.tensor([item["language"] for item in samples], device=device),
    }


def gpt_loss(model, batch: dict):
    base = model
    texts, codes = batch["texts"], batch["codes"]
    voice = base.spk_emb_proj(batch["style"]) + batch["emotion"]
    conditions = torch.cat((voice.unsqueeze(1), voice.new_zeros(voice.size(0), 2, voice.size(1))), dim=1)
    text_emb = base.text_embedding(texts) + base.text_pos_embedding(texts)
    text_emb = text_emb + base.lang_embedding(batch["language"]).unsqueeze(1)
    code_emb = base.mel_embedding(codes) + base.mel_pos_embedding(codes)
    embeddings = torch.cat((conditions, text_emb, code_emb), dim=1)
    text_mask = torch.arange(texts.size(1), device=texts.device).unsqueeze(0) < batch["text_lengths"].unsqueeze(1)
    code_mask = torch.arange(codes.size(1), device=codes.device).unsqueeze(0) < batch["code_lengths"].unsqueeze(1)
    mask = torch.cat((torch.ones_like(text_mask[:, :1]).expand(-1, 3), text_mask, code_mask), dim=1)
    states = base.gpt(inputs_embeds=embeddings, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
    logits = base.mel_head(base.final_norm(states[:, -codes.size(1):]))
    return F.cross_entropy(logits.transpose(1, 2), batch["targets"], ignore_index=-100)
