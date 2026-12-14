# 外部模型接入设计（External Models）

日期：2026-12-14
状态：待评审
范围：backend（表 / 路由 / litellm 适配层 / 集成接缝）+ app（模型页 UI / 选择器注入 / i18n）+ 打包

## 1. 背景与目标

Voicebox 目前只有语言模型能接外部端点（捕获设置里的 `custom_llm_endpoint` /
`custom_llm_model` / `custom_llm_api_key`，走 `OpenAICompatLLMBackend`），语音生成与
语音转录只能跑本地引擎。`/v1` 路由则是 Voicebox 对外提供 OpenAI 兼容 API。

本设计补上反方向：**接入外部模型**。心智模型是"壳子模型"——软件里以一个模型条目的
形态出现（名字、状态、可选方式都和本地模型一致），背后实际调用外部端点，从而分层管理。
三类能力都支持：**语音生成（TTS）、语音转录（STT）、语言模型（LLM）**。

## 2. 已确认决策

| 决策点 | 结论 |
| --- | --- |
| 接入协议 | OpenAI 兼容协议（`chat/completions`、`audio/speech`、`audio/transcriptions`） |
| 使用形态 | 壳子模型：模型条目注入 `/models/status`、引擎选择器、转录选择器 |
| 每能力数量 | 多个（列表语义，模型页卡片并列） |
| LLM 与 `custom_llm_*` | 归并进模型页：外部模型表成为单一数据源，`custom_llm_*` 变为其视图 |
| 架构方案 | 方案 A：模型层一等公民（表 + 路由 + wrapper + 接缝注入） |
| 适配层 | **litellm**（v1.113.4 验证）：三类能力全走 `aspeech` / `atranscription` / `acompletion`；`OpenAICompatLLMBackend` 退役 |

litellm 取舍记录：换来 100+ provider 适配、重试/超时/错误归一化、异步接口；代价是
+130 个依赖（litellm 本体 186 MB，冻结二进制估计 +150~250 MB）、import 期价格表拉取、
PyInstaller `collect_submodules('litellm')`。钉版本于 requirements.txt。

## 3. 数据模型与路由

### 3.1 表 `external_models`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | int pk | 主键 |
| `capability` | str | `tts` / `stt` / `llm` |
| `label` | str nullable | 显示名；空则用 `model` |
| `base_url` | str | OpenAI 兼容基址（含 `/v1`，沿用 custom_llm 约定，尾斜杠容忍） |
| `model` | str | litellm 模型串（`openai/gpt-4o-mini-tts`、`azure_tts/…`、裸名按 openai 处理） |
| `api_key` | str nullable | 响应脱敏：只回 `api_key_configured` 布尔 |
| `voice` | str nullable | 仅 TTS：送给外部服务的 voice；空则省略该参数 |
| `is_default` | bool | 每能力至多一个 true；LLM 精炼/性格重写用 default 行 |
| `created_at` | datetime | 创建时间 |

### 3.2 路由 `/external-models`

- `GET` 列表（含 `api_key_configured`）
- `POST` 创建 / `PUT /{id}` / `DELETE /{id}`
- `POST /{id}/test` → `{ok, detail}`，按能力探测：
  - tts：`aspeech(model, input="ping", response_format="pcm", voice?)` 拿到字节即通
  - stt：`atranscription(model, file=<0.2s 静音 wav>, language=None)` 拿到文本即通（静音 wav 由服务端内存生成，无素材文件）
  - llm：`acompletion(model, messages=[{"role":"user","content":"ping"}], max_tokens=1)`
- 服务层 `backend/services/external_models.py`，仿 `services/settings.py` 的写法；
  default 唯一性在服务层强制（设新 default 时清旧）。

## 4. litellm 适配层（`backend/backends/external_backend.py`）

三个类实现现有 backend 接口，跳过下载/加载路径（`is_loaded` 恒真、`load_model` no-op，
沿用 `OpenAICompatLLMBackend` 的既有约定）：

| 类 | 调用的 litellm API | 映射 |
| --- | --- | --- |
| `ExternalTTSBackend` | `litellm.aspeech` | `model=row.model`、`input=text`、`voice=row.voice or None`、`api_base=row.base_url`、`api_key=row.api_key or None`、`response_format="wav"`、`timeout=120` → 字节 → soundfile 解码为 (ndarray, sample_rate) |
| `ExternalSTTBackend` | `litellm.atranscription` | `model=row.model`、`file=<wav bytes io>`、`language=row 请求语言 or None`、`api_base`、`api_key`、`timeout=600` → `.text`；`transcribe_timed` 的调用形状见 §4.1；`unload_model` no-op（stt_router._unload_idle 会调） |
| `ExternalLLMBackend` | `litellm.acompletion` | `model`、`messages`、`api_base`、`api_key`、`timeout=120`；取代 `OpenAICompatLLMBackend` |

错误处理：litellm 异常（含 `litellm.exceptions.*`）转成带 provider 信息的一句话，交给
现有 generation / transcribe 错误路径（`describe_generation_error` 等）；不静默回退本地引擎。
DELETE 之后持久化的 stt_model / engine 指向已删行（工厂/路由缓存 miss）同样经现有错误路径
给一句话，不静默回退。

### 4.1 协议契合细则（评审补全）

- **STT `transcribe_timed`**：`STTBackend` 协议要求 `transcribe_timed(...) -> TimedTranscript`
  （backend/backends/__init__.py:252）。外部行映射到 litellm
  `atranscription(response_format="verbose_json", timestamp_granularities=["word"] 或 ["segment"])`，
  把 segments/words 填进 TimedTranscript；只要文本时走 `transcribe` → `.text`（words 留 None）。
- **STT 语言规则**：外部行没有语言表 — `stt_router._resolve` 里的 `stt_language_error(size, language)`
  对外部 id 跳过校验，language 原样透传给 API；捕获页的语言选择器照旧生效。
- **TTS `generate(text, voice_prompt, language, seed, instruct)`**：`voice_prompt` 字典忽略
  （外部 voice 来自行配置 `row.voice`；空则发 `alloy` —— litellm 的 OpenAI TTS
  适配器强制要求 voice 字符串）；`instruct` 映射到
  `aspeech(instructions=...)`（litellm 原生支持）；`language` / `seed` 丢弃并文档化。
- **`create_voice_prompt` / `combine_voice_prompts`**：返回 None（外部无预设 voice）。运行时守卫是
  profiles.py 的 `CLONING_ENGINES` / `DESIGN_ENGINES` 检查（profiles.py:706-707）— 外部引擎
  永不进入；engine_capabilities 旗标只负责隐藏 UI。
- **`_get_model_path`**：返回 `row.model`（供需要路径/标识的管道回显）。
- **`ExternalLLMBackend._is_model_cached`**：实现为恒真（远端持有模型），避免 dub
  translate 的 Qwen 缓存路径误入。
- **`ExternalLLMBackend.model_size`**：property → `row.model`。routes/llm.py:35 的 remote 分支读
  `backend.model_size`，services/llm.py:23（`resolve_model_size`）也返回它作持久化标签 —
  缺了它 /llm/generate 的 remote 路径 AttributeError 500（OpenAICompatLLMBackend 同法，
  openai_compat_backend.py:62）。
- **`ExternalTTSBackend._is_model_cached(model_size=None)`**：恒真。流式端点的 else 分支
  （backends/__init__.py:1012）与 dub/voice.py:158 会对外部引擎 duck-type 调用它；§9 的
  「流式 TTS 不支持外部」在流式端点显式门控，此方法作 duck-type 兜底。

## 5. 集成接缝

1. **`/models/status`**：每个外部行注入一条 `ModelStatus`：`model_name="external:<capability>:<id>"`、
   `display_name=label or model`、`downloaded=True`、`remote=True`、无下载进度。
   **注意（评审纠正）**：`remote` 字段现在在 `CapabilityReadiness` 上（backend/models.py:603），
   `ModelStatus` 没有 — 计划里给 `ModelStatus` 新增 `remote: bool = False`；前端用它隐藏
   下载进度、改显「外部」徽章。
2. **引擎选择器**（`EngineModelSelector`）：从 models/status 动态追加外部 TTS 选项，
   value `external:tts:<id>`；无预设 voice picker（voice 来自配置）。外部 TTS 选项
   **绕过** `isProfileCompatibleWithEngine` 过滤（EngineModelSelector.tsx:169）— profile voice
   对外部模型无意义。
3. **STT 选择器**（CapturesTab / CapturesPage）：追加外部转录条目，值 `external:stt:<id>`；
   `stt_router` 加分支解析到 `ExternalSTTBackend`。**评审补全**：`stt_model` 在
   `CaptureSettingsResponse` / `CaptureSettingsUpdate` 上是正则校验
   `^(base|small|medium|large|turbo|parakeet-v3)$`（backend/models.py:293,349）— 扩展为
   `^(base|small|medium|large|turbo|parakeet-v3|external:stt:\d+)$`；readiness 按
   `get_stt_model_configs()` 查配置处（routes/captures.py:211）加外部分支；前端
   `sttModelFullLabel`（app/src/lib/constants/stt.ts）加 external 用例。**入口补全**：
   routes/transcription.py:110-145 的 STT_MODEL_SIZES 校验与路由前 `stt_language_error`、
   routes/openai_compat.py:693、mcp_server/tools.py:336、services/dub/transcribe.py:48
   （`pick_whisper_size`）都接受 `external:stt:<id>`；路由 `_is_model_cached`（经
   `stt_engine()` 对未知 id 委托 whisper）对外部 id 视为 cached/loaded，跳过下载/202 流程。
4. **TTS 接线**：`get_tts_backend_for_engine("external:tts:<id>")` 解析行 → `ExternalTTSBackend`；
   `load_engine_model` 对外部引擎 no-op。**评审补全**：该工厂是同步函数、无 DB session
   （backend/backends/__init__.py:1291）— 行数据由服务层维护内存缓存（启动填充、每次 CRUD
   刷新），工厂查缓存；`_tts_backends` 全局缓存的实例在 `PUT /{id}` / `DELETE /{id}` 后经
   `backends.invalidate_external_backends()` 失效，避免编辑 base_url/model/voice 后读到旧实例。
5. **LLM 归并**：`CaptureSettings` 的 `custom_llm_endpoint/model/api_key` 改为 default `llm` 行的
   视图（getter 读行、setter upsert 行）；旧 DB 列保留不删（回滚保险）。启动迁移：旧列有值且
   无 llm 行时自动建一行（`is_default=True`）。`services/llm.py` 与 `backends/__init__.py` 里对
   `OpenAICompatLLMBackend` 的 isinstance 判断改指 `ExternalLLMBackend`。**评审补全**：
   生产代码共 **4 处** isinstance — services/llm.py:22、backends/__init__.py:979、
   routes/llm.py:32,92（/llm/generate 的尺寸校验与 502 整形）、services/dub/translate.py:139
   （`_resolve_backend` 远端分支）；另有 ~30 处测试引用（test_openai_compat_*、
   test_dub_translate）随迁移更新。经 `PUT /external-models/{id}` 改 default llm 行时，
   与捕获设置写路径一样推送 `backends.set_llm_config(...)`。
6. **`engine_capabilities`**：为 external 引擎出动态条目（能力旗标按外部 TTS 实际支持面：
   无 voice design / 无 custom voice）。
7. **枚举校验扩展**（实现期补全）：`GenerationRequest` 等 4 处 engine 正则加
   `|external:tts:\d+`；readiness 的 speech / dictation / transcription 能力加外部分支
   （`_external_capability`：ready + remote=true，行不存在则 needs_setup）；
   `require_speech_model_downloaded` 对外部引擎天然 no-op（config 查不到即返回）。
8. **litellm provider 前缀**（实现期补全）：裸 model 名自动加 `openai/` 前缀
   （`_litellm_model`）—— litellm 要求 provider 前缀，api_base 仍指向自定义服务器。

## 6. UI（模型页）

- 模型列表上方「外部模型」区块：每行一张卡片 — 能力徽章（语音生成 / 语音转录 / 语言模型）、
  显示名、`base_url` + `model`（等宽字）、测试按钮（内联显示上次 `{ok, detail}`）、
  编辑 / 删除 / 设默认。
- 「添加外部模型」按钮 → Dialog（shadcn + react-hook-form + zod，复用现有模式）：
  能力选择、名称（可选）、base URL、model、API key（password 输入）、voice（仅 TTS 显示）、
  默认开关。
- **评审补全**：`ModelManagement` 带 `capability` prop 嵌入（ModelsTab.tsx:10）— 外部模型区块
   按当前 capability 过滤显示对应行；showAll 视图显示全部。
- 11 语言 i18n（en / zh-CN / zh-TW / ja / ko / es / fr / it / pt-BR / vi / bn）。

## 7. 依赖与打包

- `requirements.txt` 增加 `litellm==1.113.4`（钉死；litellm 发版快）。
- `backend/voicebox-server.spec` / `build_binary.py`：`collect_submodules('litellm')`；
  验证冻结二进制里 litellm 动态导入完整（aspeech / atranscription / acompletion 三条路径冒烟）。
- 已知启动开销：litellm import 期从 raw.githubusercontent 拉模型价格表，网络不通时重试 3 次；
  构建冒烟时测启动耗时；**计划期决策**（非纯调研）：若拖慢启动则抑制拉取或预置缓存 JSON
  兜底。

## 8. 测试

- wrapper：httpx MockTransport 注入 litellm（或 litellm mock），断言三种请求的
  model / voice / api_base / response_format 映射与音频解码。
- service：CRUD、default 唯一性、`custom_llm_*` 迁移与视图读写。
- 路由：round-trip（含脱敏字段）。
- 前端：biome + tsc；选择器注入逻辑单测（纯函数部分）。

## 9. 不做（YAGNI）

- 流式 TTS / 流式转录；外部模型成本统计；voice cloning 映射到外部 voice；
  非 OpenAI 兼容协议适配器（litellm 已覆盖，UI 不暴露 provider 选择）；
  外部模型健康巡检后台任务（test 按钮按需探测）。