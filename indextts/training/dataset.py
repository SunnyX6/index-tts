from __future__ import annotations

import torch
import torchaudio

from indextts.engine import decode_audio
from indextts.utils.tokenizer import lang_to_token


def prepare_samples(samples: list[dict], audios: list[bytes], ensure_active) -> list[dict]:
    result = []
    for sample, content in zip(samples, audios, strict=True):
        ensure_active()
        result.append({**sample, "waveform": torch.from_numpy(decode_audio(content)).unsqueeze(0)})
    return result


@torch.no_grad()
def extract_features(tts, samples: list[dict], ensure_active) -> list[dict]:
    features = []
    device = tts.device
    for index, sample in enumerate(samples):
        ensure_active()
        audio = sample["waveform"]
        audio_16k = torchaudio.functional.resample(audio, 22050, 16000)
        inputs = tts.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
        semantic = tts.get_emb(inputs["input_features"].to(device), inputs["attention_mask"].to(device))
        codes = tts.get_scode(semantic)
        text = tts.normalize_text(sample["text"], sample["language"])
        tokens = tts.tokenizer.encode(f'<|{sample["language"]}|> ' + text, allowed_special="all")
        if len(tokens) > tts.cfg.gpt.max_text_tokens or codes.size(1) > tts.cfg.gpt.max_mel_tokens:
            raise ValueError(f"第 {index + 1} 条训练样本超过模型序列长度，请先切分音频并校正对应文本")
        ensure_active()
        mel = tts.mel_fn(audio.to(device).float())
        lengths = torch.tensor([mel.size(2)], device=device)
        mu_prompt = tts.s2mel.models["length_regulator"](semantic, ylens=lengths, n_quantizers=3, f0=None)[0]
        decoded_codes = tts.semantic_codec.decode(codes)
        mu_target = tts.s2mel.models["length_regulator"](decoded_codes, ylens=lengths, n_quantizers=3, f0=None)[0]
        # 声纹与情绪条件使用参考录音的前十五秒，与克隆入口保持一致。
        reference = audio_16k[:, :15 * 16000]
        bank = torchaudio.compliance.kaldi.fbank(reference.to(device), num_mel_bins=80, dither=0, sample_frequency=16000)
        style = tts.campplus_model((bank - bank.mean(dim=0, keepdim=True)).unsqueeze(0))
        ref_inputs = tts.extract_features(reference, sampling_rate=16000, return_tensors="pt")
        ref_semantic = tts.get_emb(ref_inputs["input_features"].to(device), ref_inputs["attention_mask"].to(device))
        emotion = tts.gpt.get_emovec(ref_semantic, torch.tensor([ref_semantic.shape[-1]], device=device))
        features.append({
            "text": torch.tensor(tokens, dtype=torch.long),
            "language": lang_to_token(sample["language"]),
            "codes": codes.squeeze(0).long().cpu(),
            "style": style.squeeze(0).float().cpu(),
            "emotion": emotion.squeeze(0).float().cpu(),
            "mel": mel.squeeze(0).cpu(),
            "mu_prompt": mu_prompt.squeeze(0).cpu(),
            "mu_target": mu_target.squeeze(0).cpu(),
        })
    ensure_active()
    return features
