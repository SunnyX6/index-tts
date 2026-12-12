from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from api.queue import ComputeQueue, QueueError
from api.schemas import CancelRequest, CloneRequest, TrainRequest, TranscribeRequest
from asr.model import AsrModel
from indextts.engine import IndexTTSEngine

logger = logging.getLogger(__name__)
RequestId = Annotated[str, Query(min_length=1, pattern=r"\S")]


async def read_multipart(request: Request, schema, file_fields: set[str], json_fields: set[str]):
    values, files = {}, {name: [] for name in file_fields}
    async with request.form() as form:
        for name, value in form.multi_items():
            if name in file_fields:
                if not isinstance(value, UploadFile):
                    raise ValueError(f"{name} 必须上传文件")
                content = await value.read()
                if not content:
                    raise ValueError(f"{name} 不能上传空文件")
                files[name].append(content)
            else:
                if isinstance(value, UploadFile):
                    raise ValueError(f"不支持的文件字段：{name}")
                if name in values:
                    raise ValueError(f"字段不能重复：{name}")
                if name in json_fields:
                    try:
                        value = json.loads(value)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{name} 必须是有效的 JSON") from error
                values[name] = value
    return schema.model_validate(values).model_dump(), files


def validation_message(error) -> str:
    messages = []
    for item in error.errors():
        name = ".".join(str(part) for part in item["loc"])
        context = item.get("ctx", {})
        kind = item["type"]
        if kind == "value_error":
            reason = str(context["error"])
        elif kind == "missing":
            reason = "缺少必填参数"
        elif kind == "extra_forbidden":
            reason = "不支持该参数"
        elif kind == "literal_error":
            reason = f"必须为 {context['expected']}"
        elif kind in ("greater_than", "greater_than_equal", "less_than", "less_than_equal"):
            operators = {"greater_than": ("gt", ">"), "greater_than_equal": ("ge", "≥"), "less_than": ("lt", "<"), "less_than_equal": ("le", "≤")}
            key, operator = operators[kind]
            reason = f"必须 {operator} {context[key]}"
        elif kind in ("string_too_short", "too_short"):
            reason = f"长度不能小于 {context['min_length']}"
        elif kind in ("string_too_long", "too_long"):
            reason = f"长度不能大于 {context['max_length']}"
        else:
            reason = f"参数类型或格式错误（{kind}）"
        messages.append(f"{name}：{reason}" if name else reason)
    return "；".join(messages)


def create_server(config) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        engine = IndexTTSEngine(config.model_paths, config.output_dir, config.device, config.clear_vram)
        asr = AsrModel(config.asr_model_id, config.asr_model_path, config.device, config.clear_vram)
        queue = ComputeQueue(config.max_queue_size)
        app.state.engine, app.state.asr, app.state.queue = engine, asr, queue
        try:
            yield
        finally:
            await asyncio.to_thread(queue.close)
            engine.clear()
            asr.clear()

    app = FastAPI(title="IndexTTS 2.5 本地语音服务", version="2.5", lifespan=lifespan)

    async def failure(request, error):
        if isinstance(error, (ValidationError, RequestValidationError)):
            return JSONResponse({"success": False, "message": validation_message(error)}, status_code=422)
        if isinstance(error, QueueError):
            status = error.status
        elif isinstance(error, FileNotFoundError):
            status = 404
        elif isinstance(error, FileExistsError):
            status = 409
        elif isinstance(error, CancelledError):
            status = 409
        elif isinstance(error, ValueError):
            status = 422
        elif isinstance(error, HTTPException):
            return JSONResponse({"success": False, "message": f"HTTP 请求错误：{error.detail}"}, status_code=error.status_code)
        else:
            status = 500
            logger.error("执行失败", exc_info=error)
        return JSONResponse({"success": False, "message": str(error)}, status_code=status)

    for error_type in (ValidationError, RequestValidationError, QueueError, FileNotFoundError, FileExistsError, CancelledError, ValueError, HTTPException, Exception):
        app.add_exception_handler(error_type, failure)

    async def execute(request_id, action):
        future = app.state.queue.submit(request_id, action)
        try:
            result = await asyncio.shield(asyncio.wrap_future(future))
        except asyncio.CancelledError:
            if future.done():
                # 并发 Future 的取消异常在 asyncio 中会转换类型。
                future.result()
            app.state.queue.cancel(request_id)
            raise
        return {"success": True} if result is None else {"success": True, "data": result}

    @app.get("/api/healthz")
    async def health():
        return {"success": True, "data": {"version": "2.5", "device": config.device, "modelIds": list(config.model_paths), "asrModelId": config.asr_model_id}}

    @app.post("/api/transcribe")
    async def transcribe(request: Request, requestId: RequestId):
        payload, files = await read_multipart(request, TranscribeRequest, {"audios"}, set())
        if not files["audios"]:
            raise ValueError("请上传至少一个录音")

        def run(ensure_active):
            app.state.engine.clear()
            return app.state.asr.transcribe(payload, files["audios"], ensure_active)

        return await execute(requestId, run)

    @app.post("/api/train")
    async def train(request: Request, requestId: RequestId):
        payload, files = await read_multipart(request, TrainRequest, {"sampleAudios"}, {"samples", "gpt", "cfm"})
        if len(payload["samples"]) != len(files["sampleAudios"]):
            raise ValueError("sampleAudios 与 samples 必须按顺序一一对应")

        def run(ensure_active):
            app.state.asr.clear()
            return app.state.engine.train(payload, files["sampleAudios"], ensure_active)

        return await execute(requestId, run)

    @app.get("/api/train")
    async def list_training(modelId: Annotated[str, Query(min_length=1, pattern=r"\S")]):
        app.state.engine.model_path(modelId)
        return {"success": True, "data": {"items": app.state.engine.registry.list(modelId)}}

    @app.delete("/api/train/{voice_id}")
    async def delete_training(voice_id: str, requestId: RequestId):
        return await execute(requestId, lambda active: app.state.engine.delete(voice_id, active))

    @app.post("/api/clone")
    async def clone(request: Request, requestId: RequestId):
        payload, files = await read_multipart(request, CloneRequest, {"refAudio", "emotionRef"}, {"emotionVector"})
        if len(files["refAudio"]) != 1:
            raise ValueError("必须上传一个音色参考录音 refAudio")
        expected = 1 if payload["emotionMode"] == "reference" else 0
        if len(files["emotionRef"]) != expected:
            raise ValueError("reference 模式必须上传一个 emotionRef，其他模式不能上传")

        def run(ensure_active):
            app.state.asr.clear()
            emotion = files["emotionRef"][0] if expected else None
            return app.state.engine.clone(payload, files["refAudio"][0], emotion, ensure_active)

        return await execute(requestId, run)

    @app.post("/api/cancel")
    async def cancel(payload: CancelRequest):
        future = app.state.queue.cancel(payload.requestId)
        try:
            await asyncio.shield(asyncio.wrap_future(future))
        except asyncio.CancelledError:
            if not future.done():
                raise
        return {"success": True}

    return app
