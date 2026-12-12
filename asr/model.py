from __future__ import annotations

from pathlib import Path

import numpy as np

from indextts.engine import decode_audio, encode_audio, release_memory


class AsrModel:
    def __init__(self, model_id: str, model_path: Path, device: str, clear_vram: bool):
        self.model_id = model_id
        self.model_path = model_path
        self.device = device
        self.clear_vram = clear_vram
        self.model = None

    def load(self, model_id: str):
        from faster_whisper import WhisperModel

        if model_id != self.model_id:
            raise ValueError(f"ASR 模型未在启动时配置：{model_id}")
        if self.model is None:
            cuda = self.device.startswith("cuda")
            self.model = WhisperModel(
                str(self.model_path),
                device="cuda" if cuda else "cpu",
                device_index=int(self.device.split(":")[1]) if cuda else 0,
                compute_type="float16" if cuda else "int8",
                local_files_only=True,
            )
        return self.model

    def clear(self) -> None:
        self.model = None
        release_memory(self.device)

    def split_audio(self, waveform: np.ndarray, seconds: float) -> list[tuple[int, np.ndarray]]:
        length = max(1, int(seconds * 16000))
        return [(start, waveform[start:start + length]) for start in range(0, len(waveform), length)]

    def transcribe(self, payload: dict, audios: list[bytes], ensure_active) -> dict:
        try:
            model = self.load(payload["modelId"])
            samples = []
            for source_index, content in enumerate(audios):
                ensure_active()
                waveform = decode_audio(content, 16000)
                clips = self.split_audio(waveform, payload["maxSegmentSeconds"]) if payload["split"] else [(0, waveform)]
                for segment_index, (start, clip) in enumerate(clips):
                    ensure_active()
                    segments, info = model.transcribe(
                        clip,
                        language=None if payload["language"] == "auto" else payload["language"],
                        task="transcribe",
                        vad_filter=True,
                    )
                    texts = []
                    for segment in segments:
                        ensure_active()
                        texts.append(segment.text.strip())
                    text = " ".join(texts).strip()
                    if not text:
                        raise ValueError(f"第 {source_index + 1} 个录音的第 {segment_index + 1} 段未识别到文本")
                    samples.append({
                        "sourceIndex": source_index,
                        "segmentIndex": segment_index,
                        "startMs": round(start * 1000 / 16000),
                        "endMs": round((start + len(clip)) * 1000 / 16000),
                        "text": text,
                        "language": info.language,
                        **encode_audio(clip, 16000),
                    })
            ensure_active()
            return {"samples": samples}
        finally:
            if self.clear_vram:
                self.clear()
