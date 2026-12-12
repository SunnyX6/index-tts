# IndexTTS 2.5 本地 HTTP 服务

独立运行本地克隆、转录和配音员训练，不依赖其他 TTS 项目。Python 环境放在项目内的 `py311`。

## 启动

```bash
./start_api_linux.sh
```

Windows 使用 `start_api_windows.bat`。脚本用 uv 准备 `py311`，原样透传所有参数。默认参数全部定义在 `main.py`，不传参数即可启动。Python 先下载主模型、配套权重和 ASR，全部准备完成后才启动 HTTP。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--host` | `0.0.0.0` | 监听地址 |
| `--port` | `8001` | HTTP 端口 |
| `--device` | `auto` | `auto`、`cpu`、`mps`、`cuda:N` |
| `--model-dir` | 项目目录下的 `models` | 唯一模型根目录 |
| `--model-id` | `IndexTeam/IndexTTS-2.5` | 主模型完整仓库 ID，后面可提供多个 ID |
| `--download-source` | `modelscope` | 支持 `modelscope`、`huggingface` |
| `--asr-model-id` | 根据下载来源确定 | ModelScope 为 `keepitsimple/faster-whisper-large-v3`；Hugging Face 为 `Systran/faster-whisper-large-v3` |
| `--output-dir` | 项目目录下的 `outputs` | 训练产物根目录 |
| `--max-queue-size` | `2` | 最多等待请求数，不含正在执行的请求 |
| `--clear-vram` / `--no-clear-vram` | 开启 | 执行结束后释放模型 |

只有一个设备参数。ASR 在 CUDA 下使用 CUDA/float16，其他设备下使用 CPU/int8。不同计算任务串行执行；切换到 ASR 时释放 TTS，切换到 TTS 时释放 ASR。训练在特征提取、GPT、CFM 三个阶段之间释放模型。

主模型按完整仓库 ID 存放；每个主模型目录包含 `config.yaml`、`gpt.pth`、`s2mel.pth`、`codec.pth`、分词器、情绪矩阵和统计文件。辅助模型位于该目录的 `hf_cache/w2v-bert-2.0/`、`hf_cache/campplus_cn_common.bin`、`hf_cache/bigvgan/`。

```text
models/
├── IndexTeam/IndexTTS-2.5/
│   ├── config.yaml
│   ├── gpt.pth
│   ├── s2mel.pth
│   ├── codec.pth
│   └── hf_cache/
└── asr/keepitsimple/faster-whisper-large-v3/
```

使用各平台官方 SDK 下载。ModelScope 的配套模型为 `AI-ModelScope/w2v-bert-2.0`、`iic/speech_campplus_sv_zh-cn_16k-common`、`nv-community/bigvgan_v2_22khz_80band_256x`；Hugging Face 对应 `facebook/w2v-bert-2.0`、`funasr/campplus`、`nvidia/bigvgan_v2_22khz_80band_256x`。

已有完整文件直接使用，缺失时下载，失败则停止启动。执行接口只加载本地权重，不下载、迁移或搜索其他目录，不自动切换下载源。不同仓库仍需使用受支持的 IndexTTS 2.5 架构。

## 通用协议

耗时请求提交后等待结果；用查询参数 `requestId` 定位取消操作。同一时刻不能提交相同标识的请求。

成功返回 `{"success": true, "data": ...}`；没有数据的成功操作返回 `{"success": true}`。失败返回 `{"success": false, "message": "具体错误"}`，同时使用对应的 HTTP 错误状态。参数错误为 422，资源不存在为 404，名称或请求冲突、执行取消为 409，队列不可用为 503，执行错误为 500。

接口使用 `multipart/form-data` 时，文件使用同名字段重复上传，JSON 字段作为 JSON 文本传入。字段名严格区分大小写，不接收其他名称。

## 服务状态

`GET /api/healthz`

```json
{"success": true, "data": {"version": "2.5", "device": "cpu", "modelIds": ["IndexTeam/IndexTTS-2.5"], "asrModelId": "keepitsimple/faster-whisper-large-v3"}}
```

服务启动表示配置的模型文件已准备完成；模型在请求执行时加载到设备。

## 转录录音

`POST /api/transcribe?requestId=转录请求标识`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `audios` | 多文件 | 至少一个录音 |
| `language` | 字符串 | 默认 `auto`，也可指定 ASR 语言编码 |
| `modelId` | 字符串 | 必填，完整 ASR 仓库 ID，必须与启动时的 `--asr-model-id` 一致 |
| `split` | 布尔值 | 默认 `false` |
| `maxSegmentSeconds` | 数字 | 开启切段时必填，范围 `(0, 30]`；关闭切段时不能传 |

切段后分别识别每段音频，返回的文本始终对应同一条返回音频。没有切段时，一份上传录音返回一条样本。这里执行原文转录，不进行翻译；没有识别到文本时明确报错。

```json
{
  "success": true,
  "data": {
    "samples": [{
      "sourceIndex": 0,
      "segmentIndex": 0,
      "startMs": 0,
      "endMs": 5200,
      "text": "天亮之前，我们一定要赶到学堂。",
      "language": "zh",
      "audioBase64": "WAV 音频的 Base64 内容",
      "mimeType": "audio/wav",
      "sampleRate": 16000,
      "durationMs": 5200
    }]
  }
}
```

调用方将文本展示给用户校正，并将最终音频与文本配对提交训练。

## 训练配音员

`POST /api/train?requestId=训练请求标识`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `modelId` | 字符串 | 必填，启动配置中的完整主模型仓库 ID |
| `trainName` | 字符串 | 必填，同一模型下同名明确报错，展示名称保留此值 |
| `sampleAudios` | 多文件 | 同一配音员的录音；至少两条，用于不同句子的参考/目标配对 |
| `samples` | JSON 数组文本 | 与录音数量、顺序一一对应的 `text`、`language` |
| `gpt` | JSON 对象文本 | GPT 阶段参数 |
| `cfm` | JSON 对象文本 | CFM 阶段参数 |

`samples` 示例：

```json
[
  {"text": "天亮之前，我们一定要赶到学堂。", "language": "zh"},
  {"text": "这一次，我不会再让你一个人面对。", "language": "zh"}
]
```

语言支持 `zh`、`en`、`ja`、`es`、`yue`、`zhen`。训练不会再次转录，也不会截断音频后保留不匹配的完整文本；超过模型序列长度的录音需要调用方切分并校正。

`gpt` 和 `cfm` 分别接收以下字段，传入 `{}` 时使用表中默认值。这些是执行初值，不代表针对任意数据集的最优配置。

| 字段 | 默认值 | 约束 |
| --- | --- | --- |
| `batchSize` | `1` | 正整数 |
| `learningRate` | `0.0001` | 大于零 |
| `numEpochs` | `5` | 正整数 |
| `gradientAccumulationSteps` | `4` | 正整数 |
| `loraRank` | `16` | 正整数 |
| `loraAlpha` | `32` | 正整数 |
| `loraDropout` | `0.05` | `[0, 1)` |

冻结基础权重，仅在 GPT 注意力投影、CFM 注意力投影上训练 LoRA。GPT 保留语言、声纹与情绪条件。CFM 以另一条同说话人录音作为参考，区分原始语义参考特征与经过编解码器的目标特征。训练轮次结束即保存，不建立验证集；通过克隆接口试听。

```json
{"success": true, "data": {"voiceId": "生成的标识", "trainName": "成年云舟", "modelId": "IndexTeam/IndexTTS-2.5"}}
```

产物直接写入以下目录，两阶段全部成功才登记 `index.json`。失败或取消清理本次未登记的目录。

```text
outputs/train/
├── index.json
└── <voiceId>/
    ├── meta.json
    └── model/
        ├── gpt/
        │   ├── adapter_config.json
        │   └── adapter_model.safetensors
        └── cfm/
            ├── adapter_config.json
            └── adapter_model.safetensors
```

上传录音和提取特征仅用于本次执行，不建立临时训练、导出或发布目录。原模型文件不修改，产物不包含合并后的基础模型。

## 查询和删除训练

`GET /api/train?modelId=IndexTeam/IndexTTS-2.5`

```json
{"success": true, "data": {"items": [{"voiceId": "生成的标识", "trainName": "成年云舟", "modelId": "IndexTeam/IndexTTS-2.5", "createdAt": "2026-12-12T12:00:00+00:00"}]}}
```

`DELETE /api/train/{voiceId}?requestId=删除请求标识`

按 `voiceId` 删除索引和产物。删除在计算队列中执行，正在使用的适配器先卸载。成功返回 `{"success": true}`。

## 克隆与试听

`POST /api/clone?requestId=克隆请求标识`

| 字段 | 默认值或要求 |
| --- | --- |
| `modelId` | 必填，启动配置中的完整主模型仓库 ID |
| `text` | 必填文本 |
| `language` | 必填，支持范围与训练一致 |
| `refAudio` | 必填音色参考录音；使用训练产物仍需要 |
| `voiceId` | 可选，不传使用原模型，传入则加载该产物的两份 LoRA |
| `emotionMode` | 可选，`reference` 或 `vector` |
| `emotionRef` | `reference` 模式必填文件，其他模式不能传 |
| `emotionVector` | `vector` 模式必填 JSON 数组文本，其他模式不能传 |
| `emotionAlpha` | `1.0`，范围 `[0, 1]` |
| `useRandom` | `false` |
| `speed` | `1.0`，大于零 |
| `seed` | `0`，范围 `[0, 4294967295]` |
| `doSample` | `true` |
| `topP` | `0.8`，范围 `(0, 1]` |
| `topK` | `30`，非负整数 |
| `temperature` | `0.8`，大于零 |
| `numBeams` | `3`，正整数 |
| `repetitionPenalty` | `10.0`，大于零 |
| `lengthPenalty` | `0.0` |
| `maxMelTokens` | `1500`，范围 `[1, 1815]` |
| `maxTextTokensPerSegment` | `120`，范围 `[1, 600]` |
| `intervalSilence` | `200` 毫秒，非负整数 |
| `textNormalization` | `true` |

八维情绪向量顺序：高兴、愤怒、悲伤、恐惧、反感、低落、惊讶、自然，每项范围 `[0, 1]`。不传情绪模式时沿用原生音色参考录音的情绪处理。语速映射为模型的 `duration_factor = 1 / speed`。

训练索引和 `meta.json` 保存完整 `modelId`，克隆时必须与训练所用模型一致。加载 LoRA 不禁用情绪参数、不固定情绪、不合并基础权重。切换模型、配音员或回到原生克隆时卸载旧适配器并清理参考音频缓存。

```json
{"success": true, "data": {"audioBase64": "WAV 音频的 Base64 内容", "mimeType": "audio/wav", "sampleRate": 22050, "durationMs": 5200}}
```

生成音频只在内存中编码并返回，由调用方决定保存位置，不写入 `outputs/audio`。

## 取消

`POST /api/cancel`，请求类型为 `application/json`：

```json
{"requestId": "待取消的请求标识"}
```

等待请求立即移除；正在执行的请求在训练步、生成 token、CFM 迭代及转录片段边界检查取消。接口等待执行退出并完成清理后返回。已经登记成功的训练结果不会被最后到达的取消信号反转。

## 实现参考

训练条件与两阶段目标参考 [GPT 训练实现](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/main/webui_app/training/gpt_lora.py)、[CFM 训练实现](https://github.com/SrQingChen/IndexTTS-2.5-Pro/blob/main/webui_app/training/cfm_lora.py)。本项目不依赖其 WebUI 或训练调度代码。适配器管理使用 PEFT，HTTP 使用 FastAPI，转录使用 faster-whisper。
