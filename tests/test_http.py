import io
import json
import sys
from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api.queue import ComputeQueue
from api.server import create_server
from asr.model import AsrModel
from indextts.engine import IndexTTSEngine, decode_audio, encode_audio
from indextts.training.registry import VoiceRegistry
from main import build_arg_parser, build_config, download_model, prepare_models

MODEL_ID = "IndexTeam/IndexTTS-2.5"
ASR_MODEL_ID = "keepitsimple/faster-whisper-large-v3"


def wave_bytes():
    buffer = io.BytesIO()
    sf.write(buffer, np.sin(np.arange(1600) * 0.2).astype(np.float32), 16000, format="WAV")
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(IndexTTSEngine, "clear", lambda self: None)
    monkeypatch.setattr("asr.model.AsrModel.clear", lambda self: None)
    config = SimpleNamespace(model_paths={MODEL_ID: tmp_path / "models" / MODEL_ID}, asr_model_id=ASR_MODEL_ID, asr_model_path=tmp_path / "models" / "asr" / ASR_MODEL_ID, output_dir=tmp_path / "outputs", device="cpu", clear_vram=True, max_queue_size=2)
    with TestClient(create_server(config)) as instance:
        yield instance


def write_adapters(path):
    for stage in ("gpt", "cfm"):
        target = path / "model" / stage
        target.mkdir(parents=True)
        (target / "adapter_config.json").write_text("{}")
        (target / "adapter_model.safetensors").write_bytes("测试产物".encode())


def test_startup_defaults():
    args = build_arg_parser().parse_args([])
    assert args.port == 8001
    assert args.model_dir.name == "models"
    assert args.output_dir.name == "outputs"
    assert args.model_id == [MODEL_ID]
    assert args.download_source == "modelscope"
    assert not hasattr(args, "asr_device")
    assert not hasattr(args, "asr_model_dir")


def test_audio_memory_roundtrip():
    content = wave_bytes()
    audio = decode_audio(content, 22050)
    result = encode_audio(audio, 22050)
    assert len(audio) == 2205
    assert result["durationMs"] == 100
    assert result["mimeType"] == "audio/wav"
    with pytest.raises(ValueError, match="无法解码"):
        decode_audio("损坏录音".encode())


@pytest.mark.parametrize("split", [False, True])
def test_transcribe_audio_and_text_stay_paired(tmp_path, monkeypatch, split):
    asr = AsrModel(ASR_MODEL_ID, tmp_path, "cpu", True)
    lengths = []
    cleared = []

    def transcribe(clip, **options):
        assert options == {"language": None, "task": "transcribe", "vad_filter": True}
        lengths.append(len(clip))
        return iter([SimpleNamespace(text=f"第 {len(lengths)} 段")]), SimpleNamespace(language="zh")

    monkeypatch.setattr(asr, "load", lambda size: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(asr, "clear", lambda: cleared.append(True))
    result = asr.transcribe({"modelId": ASR_MODEL_ID, "language": "auto", "split": split, "maxSegmentSeconds": 0.05 if split else None}, [wave_bytes()], lambda: None)
    samples = result["samples"]
    assert lengths == ([800, 800] if split else [1600])
    assert [item["text"] for item in samples] == [f"第 {index + 1} 段" for index in range(len(lengths))]
    assert [item["startMs"] for item in samples] == ([0, 50] if split else [0])
    assert [item["endMs"] for item in samples] == ([50, 100] if split else [100])
    assert all(item["durationMs"] == item["endMs"] - item["startMs"] for item in samples)
    assert cleared == [True]


def test_transcribe_empty_text_releases_model(tmp_path, monkeypatch):
    asr = AsrModel(ASR_MODEL_ID, tmp_path, "cpu", True)
    cleared = []
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: (iter([]), SimpleNamespace(language="zh")))
    monkeypatch.setattr(asr, "load", lambda size: model)
    monkeypatch.setattr(asr, "clear", lambda: cleared.append(True))
    with pytest.raises(ValueError, match="未识别到文本"):
        asr.transcribe({"modelId": ASR_MODEL_ID, "language": "zh", "split": False}, [wave_bytes()], lambda: None)
    assert cleared == [True]


def test_registry_success_reopen_and_delete(tmp_path):
    registry = VoiceRegistry(tmp_path)
    with registry.training_directory() as (voice_id, path):
        write_adapters(path)
        result = registry.register(voice_id, "成年云舟", MODEL_ID, {})
    assert result == {"voiceId": voice_id, "trainName": "成年云舟", "modelId": MODEL_ID}
    restored = VoiceRegistry(tmp_path)
    assert restored.load(voice_id)[0]["trainName"] == "成年云舟"
    with pytest.raises(FileExistsError):
        restored.assert_name_available("成年云舟", MODEL_ID)
    restored.delete(voice_id)
    assert restored.list(MODEL_ID) == []
    assert not path.exists()


@pytest.mark.parametrize("error", [RuntimeError("训练失败"), CancelledError("请求取消")])
def test_registry_cleans_failed_training(tmp_path, error):
    registry = VoiceRegistry(tmp_path)
    with pytest.raises(type(error)):
        with registry.training_directory() as (_, path):
            write_adapters(path)
            raise error
    assert not path.exists()
    assert registry.list(MODEL_ID) == []


def test_registry_index_failure_does_not_publish(tmp_path, monkeypatch):
    registry = VoiceRegistry(tmp_path)

    def fail_index(items):
        raise OSError("索引写入失败")

    monkeypatch.setattr(registry, "_write_index", fail_index)
    with pytest.raises(OSError):
        with registry.training_directory() as (voice_id, path):
            write_adapters(path)
            registry.register(voice_id, "成年云舟", MODEL_ID, {})
    assert not path.exists()
    assert registry.list(MODEL_ID) == []


def test_queue_cancel_waits_for_computation():
    queue = ComputeQueue(2)
    started, finish = Event(), Event()

    def running(active):
        started.set()
        finish.wait(5)
        active()

    try:
        first = queue.submit("运行中", running)
        assert started.wait(5)
        second = queue.submit("等待中", lambda active: "完成")
        queue.cancel("等待中")
        with pytest.raises(CancelledError):
            second.result()
        queue.cancel("运行中")
        assert not first.done()
        finish.set()
        with pytest.raises(CancelledError):
            first.result(timeout=5)
    finally:
        finish.set()
        queue.close()


def test_queue_keeps_committed_success():
    queue = ComputeQueue(1)
    committed, finish = Event(), Event()

    def execute(active):
        active()
        committed.set()
        finish.wait(5)
        return "已经登记"

    try:
        future = queue.submit("训练", execute)
        assert committed.wait(5)
        queue.cancel("训练")
        finish.set()
        assert future.result(timeout=5) == "已经登记"
    finally:
        finish.set()
        queue.close()


def test_train_requires_audio_text_pairing(client):
    response = client.post("/api/train?requestId=配对", data={
        "modelId": MODEL_ID,
        "trainName": "云舟", "samples": json.dumps([{"text": "第一句", "language": "zh"}, {"text": "第二句", "language": "zh"}]),
        "gpt": "{}", "cfm": "{}",
    }, files=[("sampleAudios", ("a.wav", wave_bytes(), "audio/wav"))])
    assert response.status_code == 422
    assert "一一对应" in response.json()["message"]


def test_clone_forwards_both_emotion_modes_with_voice(client, monkeypatch):
    received = []

    def clone(self, payload, reference, emotion, active):
        active()
        received.append((payload, reference, emotion))
        return {"sampleRate": 22050}

    monkeypatch.setattr(IndexTTSEngine, "clone", clone)
    for mode in ("reference", "vector"):
        data = {"modelId": MODEL_ID, "text": "你好", "language": "zh", "voiceId": "配音员标识", "emotionMode": mode, "speed": "1.1"}
        files = [("refAudio", ("reference.wav", wave_bytes(), "audio/wav"))]
        if mode == "reference":
            files.append(("emotionRef", ("emotion.wav", wave_bytes(), "audio/wav")))
        else:
            data["emotionVector"] = "[0.1,0,0,0,0,0,0,0.2]"
        response = client.post(f"/api/clone?requestId={mode}", data=data, files=files)
        assert response.status_code == 200
    assert received[0][2] == wave_bytes()
    assert received[1][0]["emotionVector"] == [0.1, 0, 0, 0, 0, 0, 0, 0.2]
    assert all(item[0]["voiceId"] == "配音员标识" for item in received)


def test_clone_rejects_conflicting_emotion_files(client):
    response = client.post("/api/clone?requestId=情绪", data={"modelId": MODEL_ID, "text": "你好", "language": "zh"}, files=[
        ("refAudio", ("a.wav", wave_bytes())), ("emotionRef", ("b.wav", wave_bytes())),
    ])
    assert response.status_code == 422


def test_training_and_delete_http(client, monkeypatch):
    def train(self, payload, audios, active):
        active()
        with self.registry.training_directory() as (voice_id, path):
            write_adapters(path)
            return self.registry.register(voice_id, payload["trainName"], payload["modelId"], {})

    monkeypatch.setattr(IndexTTSEngine, "train", train)
    response = client.post("/api/train?requestId=训练", data={
        "modelId": MODEL_ID,
        "trainName": "成年云舟", "samples": json.dumps([{"text": "第一句", "language": "zh"}, {"text": "第二句", "language": "zh"}]),
        "gpt": "{}", "cfm": "{}",
    }, files=[("sampleAudios", ("a.wav", wave_bytes())), ("sampleAudios", ("b.wav", wave_bytes()))])
    assert response.status_code == 200
    voice_id = response.json()["data"]["voiceId"]
    assert response.json()["data"]["modelId"] == MODEL_ID
    assert client.get("/api/train", params={"modelId": MODEL_ID}).json()["data"]["items"][0]["trainName"] == "成年云舟"
    assert client.delete(f"/api/train/{voice_id}?requestId=删除").json() == {"success": True}
    assert client.get("/api/train", params={"modelId": MODEL_ID}).json()["data"]["items"] == []


def test_cancel_unknown_request(client):
    response = client.post("/api/cancel", json={"requestId": "不存在"})
    assert response.status_code == 404


def test_no_legacy_parameters(client):
    response = client.post("/api/clone?requestId=参数", data={"modelId": MODEL_ID, "text": "你好", "language": "zh", "loraName": "旧名称"}, files={"refAudio": ("a.wav", wave_bytes())})
    assert response.status_code == 422
    assert "不支持该参数" in response.json()["message"]


@pytest.mark.parametrize("source,asr_id", [("modelscope", ASR_MODEL_ID), ("huggingface", "Systran/faster-whisper-large-v3")])
def test_source_defaults_and_model_paths(tmp_path, source, asr_id):
    args = build_arg_parser().parse_args(["--download-source", source, "--device", "cpu", "--model-dir", str(tmp_path / "models"), "--output-dir", str(tmp_path / "outputs")])
    config = build_config(args)
    assert config.asr_model_id == asr_id
    assert config.asr_model_path == tmp_path / "models" / "asr" / asr_id
    assert config.model_paths == {MODEL_ID: tmp_path / "models" / MODEL_ID}


def test_python_arguments_override_defaults(tmp_path):
    args = build_arg_parser().parse_args(["--model-id", "Example/IndexTTS-2.5", "--asr-model-id", "Example/whisper", "--port", "8101", "--device", "cpu", "--model-dir", str(tmp_path), "--no-clear-vram"])
    config = build_config(args)
    assert list(config.model_paths) == ["Example/IndexTTS-2.5"]
    assert config.asr_model_id == "Example/whisper"
    assert config.port == 8101
    assert not config.clear_vram


@pytest.mark.parametrize("source,module,key", [("modelscope", "modelscope.hub.snapshot_download", "model_id"), ("huggingface", "huggingface_hub", "repo_id")])
def test_download_selected_source_and_reuse_complete_files(tmp_path, monkeypatch, source, module, key):
    calls = []

    def snapshot_download(**options):
        calls.append(options)
        for name in options["allow_patterns"]:
            (tmp_path / name).write_text("已下载", encoding="utf-8")

    monkeypatch.setitem(sys.modules, module, SimpleNamespace(snapshot_download=snapshot_download))
    download_model(MODEL_ID, tmp_path, ("config.yaml", "gpt.pth"), source)
    download_model(MODEL_ID, tmp_path, ("config.yaml", "gpt.pth"), source)
    assert calls == [{key: MODEL_ID, "local_dir": str(tmp_path), "allow_patterns": ["config.yaml", "gpt.pth"]}]


def test_download_failure_does_not_start_http(monkeypatch):
    import main

    monkeypatch.setattr(sys, "argv", ["main.py"])
    monkeypatch.setattr(main, "build_config", lambda args: object())
    def fail(config):
        raise OSError("下载失败")
    monkeypatch.setattr(main, "prepare_models", fail)
    with pytest.raises(OSError, match="下载失败"):
        main.main()


def test_incomplete_download_fails(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **options: str(tmp_path)))
    with pytest.raises(FileNotFoundError, match="gpt.pth"):
        download_model(MODEL_ID, tmp_path, ("gpt.pth",), "huggingface")


def test_partial_model_only_downloads_missing_file(tmp_path, monkeypatch):
    (tmp_path / "gpt.pth").write_bytes(b"existing-weights")
    calls = []
    def snapshot_download(**options):
        calls.append(options["allow_patterns"])
        (tmp_path / "config.yaml").write_text("version: 2.5\n")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    download_model(MODEL_ID, tmp_path, ("config.yaml", "gpt.pth"), "huggingface")
    assert calls == [["config.yaml"]]
    assert (tmp_path / "gpt.pth").read_bytes() == b"existing-weights"


def test_prepare_includes_native_dependencies(tmp_path, monkeypatch):
    import main

    config = build_config(build_arg_parser().parse_args(["--device", "cpu", "--model-dir", str(tmp_path)]))
    calls = []
    def download(model_id, directory, files, source):
        calls.append((model_id, directory, files, source))
        directory.mkdir(parents=True, exist_ok=True)
        if "config.yaml" in files:
            (directory / "config.yaml").write_text("version: 2.5\n")
    monkeypatch.setattr(main, "download_model", download)
    prepare_models(config)
    assert [call[0] for call in calls] == [MODEL_ID, "AI-ModelScope/w2v-bert-2.0", "iic/speech_campplus_sv_zh-cn_16k-common", "nv-community/bigvgan_v2_22khz_80band_256x", ASR_MODEL_ID]


def test_http_rejects_missing_model_id_and_old_asr_size(client):
    response = client.post("/api/clone?requestId=缺少模型", data={"text": "你好", "language": "zh"}, files={"refAudio": ("a.wav", wave_bytes())})
    assert response.status_code == 422
    assert "modelId" in response.json()["message"]
    response = client.post("/api/transcribe?requestId=旧规格", data={"modelSize": "large-v3"}, files={"audios": ("a.wav", wave_bytes())})
    assert response.status_code == 422


def test_registry_filters_models_and_rejects_wrong_adapter(tmp_path, monkeypatch):
    engine = IndexTTSEngine({MODEL_ID: tmp_path / "models"}, tmp_path / "outputs", "cpu", False)
    with engine.registry.training_directory() as (voice_id, path):
        write_adapters(path)
        engine.registry.register(voice_id, "云舟", MODEL_ID, {})
    assert engine.registry.list("Example/another-model") == []
    engine.registry.assert_name_available("云舟", "Example/another-model")
    engine.model_id = "Example/another-model"
    with pytest.raises(ValueError, match="不匹配"):
        engine._select_voice(voice_id)
