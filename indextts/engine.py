from __future__ import annotations

import base64
import gc
import hashlib
import io
import random
from pathlib import Path

import numpy as np

from indextts.training.registry import VoiceRegistry


def decode_audio(content: bytes, sample_rate: int = 22050) -> np.ndarray:
    import av

    chunks = []
    try:
        with av.open(io.BytesIO(content)) as container:
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
            for frame in container.decode(audio=0):
                chunks.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(frame))
            chunks.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(None))
    except (av.FFmpegError, ValueError, IndexError) as error:
        raise ValueError("无法解码上传的音频") from error
    if not chunks:
        raise ValueError("上传的音频没有可解码的声音")
    waveform = np.concatenate(chunks).astype(np.float32)
    if not np.isfinite(waveform).all():
        raise ValueError("音频包含无效采样值")
    return waveform


def encode_audio(waveform: np.ndarray, sample_rate: int) -> dict:
    import soundfile as sf

    output = io.BytesIO()
    sf.write(output, waveform, sample_rate, format="WAV", subtype="PCM_16")
    return {
        "audioBase64": base64.b64encode(output.getvalue()).decode("ascii"),
        "mimeType": "audio/wav",
        "sampleRate": sample_rate,
        "durationMs": round(len(waveform) * 1000 / sample_rate),
    }


def release_memory(device: str) -> None:
    import torch

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


class IndexTTSEngine:
    def __init__(self, model_paths: dict[str, Path], output_dir: Path, device: str, clear_vram: bool):
        self.model_paths = model_paths
        self.device = device
        self.clear_vram = clear_vram
        self.registry = VoiceRegistry(output_dir)
        self.tts = None
        self.model_id: str | None = None
        self.voice_id: str | None = None

    def model_path(self, model_id: str) -> Path:
        if model_id not in self.model_paths:
            raise ValueError(f"模型未在启动时配置：{model_id}")
        return self.model_paths[model_id]

    def load(self, model_id: str):
        model_dir = self.model_path(model_id)
        if self.model_id != model_id:
            self.clear()
        if self.tts is None:
            from indextts.infer_v2_5 import IndexTTS2

            self.tts = IndexTTS2(
                cfg_path=str(model_dir / "config.yaml"),
                model_dir=str(model_dir),
                device=self.device,
                use_bf16=False,
                use_cuda_kernel=False,
                use_deepspeed=False,
                use_accel=False,
                use_torch_compile=False,
                use_qwen_emo=False,
            )
            self.model_id = model_id
        return self.tts

    def clear(self) -> None:
        self.tts = None
        self.model_id = None
        self.voice_id = None
        release_memory(self.device)

    def _select_voice(self, voice_id: str | None) -> None:
        from indextts.training.lora import load_adapters, unload_adapters

        if self.voice_id == voice_id:
            return
        if self.voice_id is not None:
            unload_adapters(self.tts)
            self.voice_id = None
        if voice_id is not None:
            metadata, path = self.registry.load(voice_id)
            if metadata["modelId"] != self.model_id:
                raise ValueError("配音员训练产物与当前模型不匹配")
            if metadata["modelVersion"] != "2.5":
                raise ValueError("配音员产物的模型版本不是 IndexTTS 2.5")
            try:
                load_adapters(self.tts, path / "model")
            except Exception:
                self.clear()
                raise
            self.voice_id = voice_id

    def clone(self, payload: dict, ref_audio: bytes, emotion_ref: bytes | None, ensure_active) -> dict:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from indextts.infer_v2_5 import AudioPrompt

        class CancellationCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                ensure_active()
                return False

        try:
            ensure_active()
            prompt = AudioPrompt(decode_audio(ref_audio), 22050, hashlib.sha256(ref_audio).hexdigest())
            emotion = None
            if emotion_ref is not None:
                emotion = AudioPrompt(decode_audio(emotion_ref), 22050, hashlib.sha256(emotion_ref).hexdigest())
            model = self.load(payload["modelId"])
            self._select_voice(payload["voiceId"])
            ensure_active()
            random.seed(payload["seed"])
            np.random.seed(payload["seed"])
            torch.manual_seed(payload["seed"])
            sample_rate, waveform = model.infer(
                spk_audio_prompt=prompt,
                text=payload["text"],
                output_path=None,
                lang=payload["language"],
                emo_audio_prompt=emotion,
                emo_vector=payload["emotionVector"],
                emo_alpha=payload["emotionAlpha"],
                use_random=payload["useRandom"],
                duration_factor=1.0 / payload["speed"],
                interval_silence=payload["intervalSilence"],
                max_text_tokens_per_segment=payload["maxTextTokensPerSegment"],
                text_normalization=payload["textNormalization"],
                do_sample=payload["doSample"],
                top_p=payload["topP"],
                top_k=payload["topK"],
                temperature=payload["temperature"],
                num_beams=payload["numBeams"],
                repetition_penalty=payload["repetitionPenalty"],
                length_penalty=payload["lengthPenalty"],
                max_mel_tokens=payload["maxMelTokens"],
                stopping_criteria=StoppingCriteriaList([CancellationCriteria()]),
                ensure_active=ensure_active,
            )
            ensure_active()
            return encode_audio(waveform, sample_rate)
        finally:
            if self.clear_vram:
                self.clear()

    def train(self, payload: dict, audios: list[bytes], ensure_active) -> dict:
        from indextts.training.train import train_voice

        return train_voice(self, payload, audios, ensure_active)

    def delete(self, voice_id: str, ensure_active) -> None:
        ensure_active()
        if self.voice_id == voice_id:
            self.clear()
        self.registry.delete(voice_id)
