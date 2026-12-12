from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(min_length=1)]
Language = Literal["zh", "en", "ja", "es", "yue", "zhen"]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class TrainStage(RequestModel):
    batchSize: int = Field(default=1, ge=1)
    learningRate: float = Field(default=0.0001, gt=0)
    numEpochs: int = Field(default=5, ge=1)
    gradientAccumulationSteps: int = Field(default=4, ge=1)
    loraRank: int = Field(default=16, ge=1)
    loraAlpha: int = Field(default=32, ge=1)
    loraDropout: float = Field(default=0.05, ge=0, lt=1)


class TrainSample(RequestModel):
    text: Text
    language: Language


class TrainRequest(RequestModel):
    modelId: Text
    trainName: Text
    samples: list[TrainSample] = Field(min_length=2)
    gpt: TrainStage
    cfm: TrainStage


class TranscribeRequest(RequestModel):
    language: Text = "auto"
    modelId: Text
    split: bool = False
    maxSegmentSeconds: float | None = Field(default=None, gt=0, le=30)

    @model_validator(mode="after")
    def validate_split(self):
        if self.split != (self.maxSegmentSeconds is not None):
            raise ValueError("开启切段时必须提供 maxSegmentSeconds，关闭切段时不能提供")
        return self


class CloneRequest(RequestModel):
    modelId: Text
    text: Text
    language: Language
    voiceId: Text | None = None
    emotionMode: Literal["reference", "vector"] | None = None
    emotionVector: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(default=None, min_length=8, max_length=8)
    emotionAlpha: float = Field(default=1.0, ge=0, le=1)
    useRandom: bool = False
    speed: float = Field(default=1.0, gt=0)
    seed: int = Field(default=0, ge=0, le=4294967295)
    doSample: bool = True
    topP: float = Field(default=0.8, gt=0, le=1)
    topK: int = Field(default=30, ge=0)
    temperature: float = Field(default=0.8, gt=0)
    numBeams: int = Field(default=3, ge=1)
    repetitionPenalty: float = Field(default=10.0, gt=0)
    lengthPenalty: float = 0.0
    maxMelTokens: int = Field(default=1500, ge=1, le=1815)
    maxTextTokensPerSegment: int = Field(default=120, ge=1, le=600)
    intervalSilence: int = Field(default=200, ge=0)
    textNormalization: bool = True

    @model_validator(mode="after")
    def validate_emotion(self):
        if (self.emotionMode == "vector") != (self.emotionVector is not None):
            raise ValueError("emotionVector 只能在 vector 模式提供，且必须提供八个情绪权重")
        return self


class CancelRequest(RequestModel):
    requestId: Text
