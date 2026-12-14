# 外部模型接入 — 实施计划

> **状态：已实现并验证**（2026-12-15）。后端 P1/P2、前端 P3、测试 P4、打包+活体冒烟 P5 全部完成；
> 实现期补全见 spec §4.1/§5.7/§5.8 与 backend/tests/test_external_models.py。

Spec：`docs/superpowers/specs/2026-12-14-external-models-design.md`（评审通过，5239b9b）

## P1 后端数据层

1. `backend/database/models.py`：`ExternalModel` ORM（id / capability / label / base_url /
   model / api_key / voice / is_default / created_at）；`database/migrations.py` 加建表迁移
   （沿用现有幂等迁移机制）。
2. `backend/services/external_models.py`：CRUD + 每能力 default 唯一性 + 内存行缓存
   （启动填充、CRUD 刷新）+ 删除/编辑后通知 backends 失效（`invalidate_external_backends`）。
3. `backend/models.py`：`ExternalModelResponse`（`api_key_configured` 脱敏）/
   `ExternalModelUpdate`；`ModelStatus` 新增 `remote: bool = False`。
4. `backend/routes/external_models.py`：GET / POST / PUT / DELETE / POST /{id}/test
   （按能力探测：aspeech pcm / atranscription 内存静音 wav / acompletion max_tokens=1）。
   `app.py`（或 main）挂载 router。

## P2 后端适配层与接缝

5. `backend/backends/external_backend.py`：`ExternalTTSBackend`（aspeech → soundfile 解码）、
   `ExternalSTTBackend`（atranscription；transcribe_timed 走 verbose_json）、
   `ExternalLLMBackend`（acompletion；model_size / _is_model_cached 恒真）— 细则照 §4/§4.1。
6. 接缝：
   - `models/status` 注入外部条目（`external:<cap>:<id>`、remote=True、downloaded=True）
   - `get_tts_backend_for_engine("external:tts:<id>")` 查服务层缓存；`load_engine_model` no-op；
     `invalidate_external_backends()` 失效全局实例
   - `stt_router` 外部分支 + `CaptureSettings*` stt_model 正则扩展 `external:stt:\d+` +
     routes/captures.py readiness 分支 + routes/transcription.py / openai_compat.py /
     mcp_server/tools.py / dub/transcribe.py 入口接受外部 id（cached/loaded、跳过下载流）
   - `engine_capabilities` 外部引擎动态条目（无 voice design / custom voice）
   - LLM 归并：CaptureSettings `custom_llm_*` ↔ default llm 行视图；启动迁移（旧列有值且
     无 llm 行 → 建行）；isinstance 四处改指 ExternalLLMBackend；default 变更推送
     `backends.set_llm_config(...)`；`OpenAICompatLLMBackend` 退役
   - 流式端点显式门控外部引擎（§9）
7. `requirements.txt` + `litellm==1.113.4`；`backend/build_binary.py` /
   `voicebox-server.spec`：`collect_submodules('litellm')`；冻结冒烟测启动耗时（价格表拉取）。

## P3 前端（与 P1/P2 并行，契约见 spec §3/§5/§6）

8. `app/src/lib/api/types.ts` + `client.ts` + hooks：`/external-models` CRUD + test；
   `ModelStatus.remote`。
9. 模型页外部模型区块（`ModelManagement.tsx`，按 capability prop 过滤）：卡片
   （能力徽章 / 显示名 / base_url+model 等宽 / 测试结果内联 / 编辑 / 删除 / 设默认）+
   添加 Dialog（能力 / 名称 / base URL / model / api key / voice 仅 TTS / 默认开关）。
10. `EngineModelSelector` 动态追加外部 TTS 选项（绕过 profile 兼容过滤）；CapturesTab /
    CapturesPage STT 选择器追加外部条目；`lib/constants/stt.ts` external 用例。
11. i18n 11 语言。

## P4 验证

12. pytest：wrapper（litellm mock / httpx transport）三映射 + 音频解码；service CRUD /
    default 唯一 / 迁移；routes round-trip 脱敏；接缝（models/status 注入、stt 正则、
    stt_router 分支）。biome + tsc 全绿。
13. 打包 DMG + 安装 + 活体验证：建一条指向 Voicebox 自身 `/v1` 的外部 TTS 行（自托管
    openai-compat）→ test 通过 → 引擎选择器选中 → 真实生成音频；STT / LLM 行同理冒烟。

## 回滚面

- `OpenAICompatLLMBackend` 退役但类保留一版（isinstance 迁移完成后再删）。
- custom_llm_* 旧列保留不删。