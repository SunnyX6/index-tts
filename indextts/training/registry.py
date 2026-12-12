from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4


class VoiceRegistry:
    def __init__(self, output_dir: Path):
        self.root = output_dir / "train"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = RLock()
        self._items = json.loads(self.index_path.read_text(encoding="utf-8")) if self.index_path.exists() else []

    def list(self, model_id: str) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._items if item["modelId"] == model_id]

    def assert_name_available(self, train_name: str, model_id: str) -> None:
        with self._lock:
            if any(item["trainName"] == train_name and item["modelId"] == model_id for item in self._items):
                raise FileExistsError(f"训练名称已经存在：{train_name}")

    @contextmanager
    def training_directory(self):
        voice_id = uuid4().hex
        path = self.root / voice_id
        path.mkdir()
        try:
            yield voice_id, path
        finally:
            with self._lock:
                registered = any(item["voiceId"] == voice_id for item in self._items)
            if not registered:
                shutil.rmtree(path)

    def register(self, voice_id: str, train_name: str, model_id: str, options: dict) -> dict:
        with self._lock:
            self.assert_name_available(train_name, model_id)
            path = self.root / voice_id
            for stage in ("gpt", "cfm"):
                for filename in ("adapter_config.json", "adapter_model.safetensors"):
                    artifact = path / "model" / stage / filename
                    if not artifact.is_file():
                        raise FileNotFoundError(f"训练产物不完整：{artifact}")
            item = {"voiceId": voice_id, "trainName": train_name, "modelId": model_id, "createdAt": datetime.now(timezone.utc).isoformat()}
            metadata = {**item, "modelVersion": "2.5", "training": options}
            (path / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            items = [*self._items, item]
            self._write_index(items)
            self._items = items
            return {"voiceId": voice_id, "trainName": train_name, "modelId": model_id}

    def load(self, voice_id: str) -> tuple[dict, Path]:
        with self._lock:
            if not any(item["voiceId"] == voice_id for item in self._items):
                raise FileNotFoundError(f"配音员不存在：{voice_id}")
            path = self.root / voice_id
            return json.loads((path / "meta.json").read_text(encoding="utf-8")), path

    def delete(self, voice_id: str) -> None:
        with self._lock:
            _, path = self.load(voice_id)
            items = [item for item in self._items if item["voiceId"] != voice_id]
            shutil.rmtree(path)
            self._write_index(items)
            self._items = items

    def _write_index(self, items: list[dict]) -> None:
        pending = self.root / "index.json.pending"
        try:
            pending.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(self.index_path)
        finally:
            pending.unlink(missing_ok=True)
