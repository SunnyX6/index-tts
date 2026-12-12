from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
MODEL_FILES = ("config.yaml", "gpt.pth", "s2mel.pth", "codec.pth", "multilingual_zh_ja_yue_char_del.tiktoken", "wav2vec2bert_stats.pt", "feat1.pt", "feat2.pt")
ASR_FILES = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json", "vocabulary.json")


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    device: str
    model_dir: Path
    output_dir: Path
    max_queue_size: int
    clear_vram: bool
    model_paths: dict[str, Path]
    asr_model_id: str
    asr_model_path: Path
    download_source: str


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IndexTTS 2.5 本地语音服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8001, help="监听端口")
    parser.add_argument("--device", default="auto", help="计算设备：auto、cpu、mps、cuda:N")
    parser.add_argument("--model-dir", type=Path, default=ROOT_DIR / "models", help="本地模型根目录")
    parser.add_argument("--model-id", nargs="+", default=["IndexTeam/IndexTTS-2.5"], help="启动时准备的主模型完整仓库 ID")
    parser.add_argument("--download-source", choices=["modelscope", "huggingface"], default="modelscope", help="模型下载来源")
    parser.add_argument("--asr-model-id", help="ASR 完整仓库 ID，默认使用下载来源对应的 Whisper large-v3 模型")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs", help="训练产物根目录")
    parser.add_argument("--max-queue-size", type=int, default=2, help="最多等待请求数")
    parser.add_argument("--clear-vram", action=argparse.BooleanOptionalAction, default=True, help="执行后释放模型")
    return parser


def build_config(args: argparse.Namespace) -> ServerConfig:
    import torch

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    resolved = torch.device(device)
    if resolved.type == "cuda":
        index = resolved.index if resolved.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"指定的计算设备不可用：{device}")
        device = f"cuda:{index}"
        torch.cuda.set_device(index)
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("当前环境无法使用 MPS")
    elif device != "cpu":
        raise ValueError(f"不支持的计算设备：{device}")
    if args.max_queue_size < 1:
        raise ValueError("等待队列容量必须大于零")
    if not 1 <= args.port <= 65535:
        raise ValueError("端口必须在 1 到 65535 之间")
    model_dir = args.model_dir.expanduser().resolve()
    default_asr_models = {
        "modelscope": "keepitsimple/faster-whisper-large-v3",
        "huggingface": "Systran/faster-whisper-large-v3",
    }
    asr_model_id = args.asr_model_id
    if asr_model_id is None:
        asr_model_id = default_asr_models[args.download_source]
    for model_id in [*args.model_id, asr_model_id]:
        parts = model_id.split("/")
        if len(parts) != 2 or any(part in ("", ".", "..") or "\\" in part for part in parts):
            raise ValueError(f"模型必须使用完整仓库 ID：{model_id}")
    return ServerConfig(
        host=args.host, port=args.port, device=device, model_dir=model_dir,
        output_dir=args.output_dir.expanduser().resolve(), max_queue_size=args.max_queue_size,
        clear_vram=args.clear_vram,
        model_paths={model_id: model_dir / model_id for model_id in args.model_id},
        asr_model_id=asr_model_id, asr_model_path=model_dir / "asr" / asr_model_id,
        download_source=args.download_source,
    )


def download_model(model_id: str, directory: Path, files: tuple[str, ...], source: str) -> None:
    missing = [name for name in files if not (directory / name).is_file()]
    if not missing:
        logger.info("使用本地模型：%s", model_id)
        return
    logger.info("从 %s 下载模型：%s", source, model_id)
    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        snapshot_download(model_id=model_id, local_dir=str(directory), allow_patterns=missing)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model_id, local_dir=str(directory), allow_patterns=missing)
    missing = [name for name in files if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"模型 {model_id} 缺少文件：{'、'.join(missing)}")


def prepare_models(config: ServerConfig) -> None:
    from omegaconf import OmegaConf

    sources = {
        "modelscope": {
            "w2v": "AI-ModelScope/w2v-bert-2.0",
            "campplus": "iic/speech_campplus_sv_zh-cn_16k-common",
            "bigvgan": "nv-community/bigvgan_v2_22khz_80band_256x",
        },
        "huggingface": {
            "w2v": "facebook/w2v-bert-2.0",
            "campplus": "funasr/campplus",
            "bigvgan": "nvidia/bigvgan_v2_22khz_80band_256x",
        },
    }
    dependencies = sources[config.download_source]
    for model_id, directory in config.model_paths.items():
        download_model(model_id, directory, MODEL_FILES, config.download_source)
        if str(OmegaConf.load(directory / "config.yaml").version) != "2.5":
            raise ValueError(f"模型 {model_id} 不是 IndexTTS 2.5 架构")
        download_model(dependencies["w2v"], directory / "hf_cache" / "w2v-bert-2.0", ("config.json", "preprocessor_config.json", "model.safetensors"), config.download_source)
        download_model(dependencies["campplus"], directory / "hf_cache", ("campplus_cn_common.bin",), config.download_source)
        download_model(dependencies["bigvgan"], directory / "hf_cache" / "bigvgan", ("config.json", "bigvgan_generator.pt"), config.download_source)
    download_model(config.asr_model_id, config.asr_model_path, ASR_FILES, config.download_source)
    logger.info("主模型、配套权重和 ASR 已准备完成")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = build_config(build_arg_parser().parse_args())
    prepare_models(config)
    import uvicorn
    from api.server import create_server

    uvicorn.run(create_server(config), host=config.host, port=config.port, access_log=False)


if __name__ == "__main__":
    main()
