from __future__ import annotations

import logging
import math
from pathlib import Path

import torch

from indextts.engine import release_memory
from indextts.training.cfm import build_pairs, cfm_loss, collate_cfm, load_cfm
from indextts.training.dataset import extract_features, prepare_samples
from indextts.training.gpt import collate_gpt, gpt_loss, load_gpt
from indextts.training.lora import inject_adapter, save_adapter

logger = logging.getLogger(__name__)


def run_stage(stage: str, model_dir: Path, output: Path, device: str, samples: list[dict], options: dict, ensure_active) -> None:
    ensure_active()
    base = load_gpt(model_dir, device) if stage == "gpt" else load_cfm(model_dir, device)
    model = None
    optimizer = None
    trainable = []
    batch = loss = None
    try:
        model = inject_adapter(base, stage, options)
        model.train()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=options["learningRate"])
        batch_size = options["batchSize"]
        accumulation = options["gradientAccumulationSteps"]
        collate, loss_fn = (collate_gpt, gpt_loss) if stage == "gpt" else (collate_cfm, cfm_loss)
        for epoch in range(options["numEpochs"]):
            ensure_active()
            ordered = [samples[index] for index in torch.randperm(len(samples)).tolist()] if stage == "gpt" else build_pairs(samples)
            batches = [ordered[start:start + batch_size] for start in range(0, len(ordered), batch_size)]
            for group_start in range(0, len(batches), accumulation):
                group = batches[group_start:group_start + accumulation]
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for items in group:
                    ensure_active()
                    batch = collate(items, device, base)
                    loss = loss_fn(model, batch)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{stage} 训练损失出现无效数值，已停止训练")
                    (loss / len(group)).backward()
                    total_loss += loss.detach().item() / len(group)
                    del loss, batch
                ensure_active()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                logger.info("%s 训练：第 %s/%s 轮，第 %s/%s 步，损失 %.6f", stage, epoch + 1, options["numEpochs"], group_start // accumulation + 1, math.ceil(len(batches) / accumulation), total_loss)
        ensure_active()
        save_adapter(model, output, stage)
        ensure_active()
    finally:
        optimizer = None
        model = None
        base = None
        trainable = []
        batch = loss = None
        release_memory(device)


def train_voice(engine, payload: dict, audios: list[bytes], ensure_active) -> dict:
    model_id = payload["modelId"]
    model_dir = engine.model_path(model_id)
    engine.registry.assert_name_available(payload["trainName"], model_id)
    ensure_active()
    engine.clear()
    with engine.registry.training_directory() as (voice_id, directory):
        try:
            samples = prepare_samples(payload["samples"], audios, ensure_active)
            features = extract_features(engine.load(model_id), samples, ensure_active)
        finally:
            engine.clear()
        del samples
        for stage in ("gpt", "cfm"):
            run_stage(stage, model_dir, directory / "model" / stage, engine.device, features, payload[stage], ensure_active)
        ensure_active()
        return engine.registry.register(voice_id, payload["trainName"], model_id, {stage: payload[stage] for stage in ("gpt", "cfm")})
