# Voicebox 项目结构分析

> **版本**: v0.5.0 | **项目**: The open-source AI voice studio | **作者**: jamiepine

---

## 一、项目概述

Voicebox 是一个开源 AI 语音工作室，支持语音克隆、多引擎 TTS（23 种语言）、语音听写和 MCP Agent 语音 I/O。

### 技术栈总览

| 层面 | 技术 |
|------|------|
| 后端 | Python 3.12+ / FastAPI |
| 桌面前端 | React + TypeScript + Vite + TanStack Router + Zustand + shadcn/ui |
| 桌面壳 | Tauri v2 (Rust) |
| Web 前端 | React + TypeScript + Vite |
| 文档站 | Next.js + Fumadocs |
| 营销站 | Next.js |
| 包管理 | bun (JS/TS) + pip/uv (Python) |
| 代码检查 | Biome (JS/TS) + Ruff (Python) |
| 构建 | PyInstaller (后端二进制) + Vite (前端) |

---

## 二、顶层目录结构

```
voicebox/
├── .agents/          # AI Agent 技能定义（release-bump, add-tts-engine 等）
├── .github/          # CI/CD 工作流
├── app/              # 桌面端 React 前端（主应用）
├── backend/          # Python FastAPI 后端（核心逻辑）
├── data/             # 运行时数据（DB、缓存、语音配置、生成内容）
├── docs/             # 文档站
├── landing/          # 营销官网（voicebox.sh）
├── scripts/          # 构建/发布/开发辅助脚本
├── tauri/            # Tauri v2 桌面壳（Rust）
├── web/              # 浏览器前端（Docker/Web 部署）
├── Dockerfile        # 3-stage Docker 构建
├── docker-compose.yml
├── docker-compose.rocm.yml  # AMD ROCm 支持
├── justfile          # 开发者命令集
├── package.json      # bun monorepo 工作区
├── biome.json        # Biome 配置
└── .bumpversion.cfg  # 版本号管理
```

---

## 三、后端（backend/）—— 核心逻辑

### 架构层级

```
Routes (HTTP) → Services (业务逻辑) → Backends (TTS引擎)
                                       └── Database (SQLAlchemy)
MCP Server (AI Agent协议)
```

### 目录结构

```
backend/
├── main.py                  # 入口：argparse + uvicorn
├── app.py                   # FastAPI 应用工厂（CORS、中间件、生命周期）
├── server.py                # PyInstaller 打包入口
├── config.py                # 数据目录 & 模型缓存配置
├── models.py                # Pydantic 请求/响应模型
├── pyproject.toml           # Python 项目配置（Ruff, pytest）
├── requirements.txt         # 核心依赖
├── requirements-rocm.txt    # ROCm 依赖
├── requirements-mlx.txt     # Apple MLX 依赖
├── build_binary.py          # PyInstaller 构建脚本
│
├── backends/                # TTS 引擎实现（可插拔）
│   ├── base.py              # TTS 引擎抽象基类
│   ├── pytorch_backend.py   # PyTorch 共享工具
│   ├── mlx_backend.py       # Apple MLX 加速
│   ├── kokoro_backend.py             # Kokoro（82M 轻量）
│   ├── chatterbox_backend.py         # Chatterbox 多语言
│   ├── chatterbox_turbo_backend.py   # Chatterbox Turbo（情感表现）
│   ├── luxtts_backend.py             # LuxTTS（语音克隆）
│   ├── hume_backend.py               # HumeAI TADA
│   ├── qwen_custom_voice_backend.py  # Qwen CustomVoice
│   └── qwen_llm_backend.py           # Qwen3-TTS
│
├── services/                # 业务逻辑层
│   ├── tts.py               # 文字转语音编排
│   ├── transcribe.py        # 语音转文字（Whisper）
│   ├── profiles.py          # 语音配置 CRUD
│   ├── generation.py        # 音频生成管理
│   ├── captures.py          # 音频捕获/听写
│   ├── channels.py          # 音频通道管理
│   ├── effects.py           # 音频后处理特效
│   ├── stories.py           # 多轨故事编辑器
│   ├── history.py           # 生成历史
│   ├── personality.py       # 语音个性（LLM 角色）
│   ├── llm.py               # 本地 LLM 集成
│   ├── refinement.py        # 文本精炼/重写/创作
│   ├── settings.py          # 应用设置
│   ├── task_queue.py        # 异步任务队列
│   ├── cuda.py              # CUDA 检测管理
│   └── rocm.py              # ROCm 检测管理
│
├── routes/                  # FastAPI 路由
│   ├── health.py            # 健康检查
│   ├── models.py            # 模型列表
│   ├── profiles.py          # 语音配置 CRUD
│   ├── generations.py       # 音频生成
│   ├── captures.py          # 捕获/录音
│   ├── transcription.py     # 语音转文字
│   ├── audio.py             # 音频文件服务
│   ├── channels.py          # 音频通道
│   ├── effects.py           # 特效处理
│   ├── stories.py           # 故事编辑器
│   ├── history.py           # 历史记录
│   ├── settings.py          # 设置
│   ├── llm.py               # LLM 交互
│   ├── speak.py             # MCP speak 端点
│   ├── tasks.py             # 任务队列
│   ├── events.py            # SSE 事件
│   ├── cuda.py / rocm.py    # GPU 信息
│   └── mcp_bindings.py      # MCP 协议绑定
│
├── database/                # 数据库层
│   ├── session.py           # DB 会话管理
│   ├── models.py            # ORM 模型
│   ├── migrations.py        # 数据库迁移
│   └── seed.py              # 种子数据
│
├── utils/                   # 工具函数
│   ├── audio.py             # 音频处理辅助
│   ├── cache.py             # 缓存工具
│   ├── effects.py           # 音频 DSP 特效
│   ├── chunked_tts.py       # 长文本 TTS 分块与交叉淡入淡出
│   └── ...
│
├── mcp_server/              # MCP 协议服务器
│   ├── server.py            # MCP 服务端
│   ├── tools.py             # MCP 工具定义（speak, transcribe 等）
│   └── ...
│
├── mcp_shim/                # MCP 薄封装层
│
└── tests/                   # 测试套件
    ├── test_*_e2e.py        # 端到端测试
    └── fixtures/            # 测试固定数据
```

### 7 个 TTS 引擎

| 引擎 | 特点 |
|------|------|
| **Kokoro** | 82M 参数轻量级 |
| **Chatterbox** | 多语言支持 |
| **Chatterbox Turbo** | 情感表现力强 |
| **LuxTTS** | 语音克隆 |
| **Hume TADA** | HumeAI 情感语音 |
| **Qwen3-TTS** | 通义千问语音 |
| **Qwen CustomVoice** | 自定义音色 |

### 关键设计模式

- **可插拔 TTS 后端**: 所有引擎实现 `backends/base.py` 抽象基类，添加新引擎只需继承该类
- **MCP 协议**: 内置 MCP Server，AI Agent（Claude Code, Cursor, Cline 等）可通过标准协议调用语音能力

---

## 四、前端（app/）—— 桌面主应用

### 技术栈

React + TypeScript + Vite + TanStack Router + Zustand + shadcn/ui + Radix + Tailwind

### 目录结构

```
app/
├── src/
│   ├── main.tsx              # React 入口
│   ├── App.tsx               # 根组件
│   ├── router.tsx            # TanStack Router 配置
│   ├── index.css             # 全局样式（Tailwind）
│   │
│   ├── platform/             # 平台抽象层
│   ├── types/                # 共享类型
│   ├── hooks/                # React Hooks
│   │   ├── useAutoUpdater.ts
│   │   └── useThemeSync.ts
│   │
│   ├── stores/               # Zustand 状态管理
│   │   ├── audioChannelStore.ts
│   │   ├── effectsStore.ts
│   │   ├── generationStore.ts
│   │   ├── playerStore.ts
│   │   ├── serverStore.ts
│   │   ├── storyStore.ts
│   │   └── uiStore.ts
│   │
│   ├── i18n/                 # 国际化
│   │   ├── index.ts
│   │   └── locales/          # 翻译文件
│   │
│   ├── lib/                  # 工具库
│   │   ├── api/              # 自动生成的 API 客户端（OpenAPI）
│   │   ├── constants/        # 常量定义
│   │   └── utils/            # 通用工具
│   │
│   └── components/           # UI 组件
│       ├── AccessibilityGate/ # 辅助功能权限
│       ├── AppFrame/         # 主应用框架
│       ├── AudioPlayer/      # 音频播放
│       ├── AudioStudio/      # 音频工作室
│       ├── CapturePill/      # 录制捕获 UI
│       ├── DictateWindow/    # 听写覆盖窗口
│       ├── Effects/          # 音频特效 UI
│       ├── Generation/       # 音频生成 UI
│       ├── MainEditor/       # 主文本编辑器
│       ├── Sidebar.tsx       # 导航侧栏
│       ├── StoriesTab/       # 多轨故事编辑
│       ├── VoiceProfiles/    # 语音配置管理
│       └── ui/               # 通用 UI 原语（Button, Input 等）
│
├── vite.config.ts
└── package.json
```

### 主要功能页面

- **Voice Profiles**: 语音配置管理
- **Audio Generation**: TTS 生成界面
- **Audio Studio**: 音频工作区
- **Story Editor**: 多轨故事编辑
- **Effects Studio**: 音频后处理特效
- **Dictation Overlay**: 听写覆盖窗口
- **History**: 生成历史
- **Server Settings**: 服务器配置

---

## 五、桌面壳（tauri/）—— Rust 原生

### 能力

| 模块 | 功能 |
|------|------|
| `audio_capture/` | 跨平台音频捕获（macOS, Windows, Linux） |
| `hotkey_monitor.rs` | 全局热键监听 |
| `clipboard.rs` | 剪贴板操作（自动粘贴） |
| `focus_capture.rs` | 听写覆盖窗口焦点捕获 |
| `speak_monitor.rs` | Speak 事件监听 |
| `keyboard_layout.rs` | 键盘布局检测 |
| `synthetic_keys.rs` | 虚拟按键注入 |
| `accessibility.rs` | macOS 辅助功能权限 |
| `input_monitoring.rs` | 输入监控抽象 |

### Tauri v2 配置

- `tauri.conf.json`: 应用配置
- `capabilities/`: Tauri v2 能力声明
- `Entitlements.plist`: macOS 授权
- 自动更新、系统托盘

---

## 六、整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    Desktop App (Tauri v2)                    │
│  ┌─────────────────┐  ┌──────────────────────────────────┐  │
│  │  Rust Shell      │  │  React Frontend (app/)          │  │
│  │  - Audio capture │  │  - 语音配置管理                  │  │
│  │  - 全局热键       │──│  - TTS 生成                    │  │
│  │  - 剪贴板        │  │  - 音频播放/波形               │  │
│  │  - 系统托盘      │  │  - 故事编辑（多轨）              │  │
│  │  - 全局听写      │  │  - 特效工作室                   │  │
│  └─────────────────┘  │  - 听写覆盖窗口                  │  │
│                        └──────────┬───────────────────────┘  │
└───────────────────────────────────┼──────────────────────────┘
                                    │ HTTP (localhost:17493)
┌───────────────────────────────────┼──────────────────────────┐
│         Python Backend (FastAPI)  │                          │
│  ┌────────────────────────────────┴──────────────────────┐  │
│  │                    app.py / main.py                    │  │
│  │  ┌──────────┐  ┌──────────┐  ┌────────────────────┐  │  │
│  │  │ Routes   │──│ Services │──│ TTS Backends        │  │  │
│  │  │ (REST)   │  │ (业务逻辑) │  │ (可插拔引擎)        │  │  │
│  │  └──────────┘  └────┬─────┘  └────────────────────┘  │  │
│  │                      │           │ Kokoro             │  │
│  │  ┌──────────┐       │           │ Chatterbox         │  │
│  │  │ MCP      │───────┤           │ LuxTTS (语音克隆)   │  │
│  │  │ Server   │       │           │ Hume TADA          │  │
│  │  └──────────┘       │           │ Qwen3-TTS          │  │
│  │              ┌──────┴──────┐    └────────────────────┘  │
│  │              │  Database   │                            │
│  │              │ (SQLAlchemy)│                            │
│  │              └─────────────┘                            │
│  └─────────────────────────────────────────────────────────┘
│
│  其他入口: web/ (浏览器), Docker 部署, MCP AI Agent
└─────────────────────────────────────────────────────────────┘
```

---

## 七、其他关键模块

### web/ —— 浏览器前端

轻量级 Web 前端，用于 Docker/浏览器部署（无 Tauri 依赖），共享 `app/` 的 `platform/` 抽象层。

### landing/ —— 营销官网

Next.js 构建的 [voicebox.sh](https://voicebox.sh)，包含博客和文档入口。

### docs/ —— 文档站

Next.js + Fumadocs，包含 OpenAPI 规范、Docker 部署指南、MCP 协议文档等。

### scripts/ —— 构建脚本

- `build-server.sh`: PyInstaller 后端构建
- `prepare-release.sh`: 发布准备
- `generate-api.sh`: OpenAPI 客户端自动生成
- `package_cuda.py` / `package_rocm.py`: GPU 构建打包

### 基础设施配置文件

| 文件 | 作用 |
|------|------|
| `.bumpversion.cfg` | 8 个文件的版本号统一管理 |
| `Dockerfile` | 3-stage 构建（前端→Python 依赖→运行环境） |
| `docker-compose.yml` | CPU 部署（端口 17600） |
| `docker-compose.rocm.yml` | AMD ROCm 部署 |
| `justfile` | 开发者常用命令 |

---

## 八、关键设计模式

1. **可插拔 TTS 后端**: 所有引擎实现统一抽象基类，添加新引擎成本低
2. **MCP 协议支持**: 内置 MCP Server，AI Agent 可直接调用语音能力（差异化特性）
3. **平台抽象层**: `app/` 和 `web/` 共享 `platform/` 层，同一套 React 代码支持桌面和浏览器
4. **自动生成 API 客户端**: TypeScript 客户端通过 OpenAPI 规范从 Python 后端自动生成
5. **PyInstaller 打包**: 后端打包为独立二进制分发给桌面应用
6. **Monorepo**: bun workspaces 管理 4 个包（app, tauri, web, landing）
