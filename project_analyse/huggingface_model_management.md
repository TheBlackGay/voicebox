# Voicebox HuggingFace 模型下载、缓存与加载机制分析

> 本文件用于支持对该模块的改造。

---

## 一、架构总览

模型下载/加载的完整流程：

```
用户点击 "Download" (UI)
  → POST /models/download
    → background task → load_func()
      → Backend._load_model_sync()
        → model_load_progress() 上下文管理器
          → HFProgressTracker.patch_download() (tqdm 猴子补丁)
          → is_model_cached() 检查缓存
          → 如未缓存: TaskManager.start_download(), ProgressManager "Connecting..."
          → 实际模型下载 (多种方式):
              a) snapshot_download(token=None) + from_local() [Turbo, TADA]
              b) Qwen3TTSModel.from_pretrained() [Qwen, Qwen CV]
              c) KModel(repo_id=...) [Kokoro]
              d) LuxTTS(model_path=...) [LuxTTS]
              e) mlx_audio.load() / mlx_lm.load() [MLX]
              f) AutoModel.from_pretrained() [LLM, Whisper]
          → HFProgressTracker tqdm 拦截 → 回调 → ProgressManager.update_progress()
          → SSE 客户端接收实时字节级进度
          → 出错: mark_error()
          → 完成: mark_complete()
          → tqdm 补丁清理
```

### 参与的核心模块

| 模块 | 职责 |
|------|------|
| `backend/config.py` | 数据目录 & HF 缓存目录配置 |
| `backend/backends/base.py` | 缓存检查、模型加载进度跟踪 |
| `backend/utils/hf_progress.py` | tqdm 猴子补丁，拦截下载进度 |
| `backend/utils/hf_offline_patch.py` | 离线模式支持 |
| `backend/utils/progress.py` | SSE 进度流（服务端推送） |
| `backend/utils/tasks.py` | 下载任务生命周期管理 |
| `backend/utils/cache.py` | 语音 prompt 缓存（非 HF 模型缓存） |
| `backend/backends/__init__.py` | 模型注册表（repo_id 配置） |
| `backend/routes/models.py` | 模型管理 REST API |
| `backend/routes/tasks.py` | 活跃下载任务查询 |
| 各 TTS backend | 各自的 `_load_model_sync()` 实现 |

---

## 二、基础设施层

### 1. `backend/config.py` — 缓存目录配置

```python
"""
Application configuration.
Handles data directory configuration and HuggingFace cache directory overrides.
"""

import os
import sys
from pathlib import Path

# VOICEBOX_DATA_DIR env var → app config
# VOICEBOX_MODELS_DIR env var → HF_HUB_CACHE override

DATA_DIR = Path(os.environ.get("VOICEBOX_DATA_DIR", Path.home() / ".voicebox"))

# Override HuggingFace cache directory if VOICEBOX_MODELS_DIR is set
VOICEBOX_MODELS_DIR = os.environ.get("VOICEBOX_MODELS_DIR")
if VOICEBOX_MODELS_DIR:
    os.environ["HF_HUB_CACHE"] = VOICEBOX_MODELS_DIR

# The fallback value of HF_HUB_CACHE is used by huggingface_hub internally.
# We reload the constant from env so that our code can reference it directly.
try:
    import huggingface_hub.constants as hf_constants

    # Force re-read from env in case it was set after import
    hf_constants.HF_HUB_CACHE = os.environ.get(
        "HF_HUB_CACHE",
        str(Path.home() / ".cache" / "huggingface" / "hub"),
    )
except ImportError:
    hf_constants = None


def get_data_dir() -> Path:
    return DATA_DIR


def get_cache_dir() -> Path:
    return DATA_DIR / "cache"


def get_models_dir() -> Path:
    return DATA_DIR / "models"


def get_db_path() -> Path:
    return DATA_DIR / "voicebox.db"


def get_db_url() -> str:
    db_path = get_db_path()
    return f"sqlite:///{db_path}"


def get_hf_cache_dir() -> str:
    if hf_constants:
        return hf_constants.HF_HUB_CACHE
    return os.environ.get(
        "HF_HUB_CACHE",
        str(Path.home() / ".cache" / "huggingface" / "hub"),
    )
```

**关键逻辑：** 模块导入时，如设置 `VOICEBOX_MODELS_DIR` 环境变量，会覆盖 `HF_HUB_CACHE`，让所有 `huggingface_hub` 下载指向自定义路径。默认路径是 `~/.cache/huggingface/hub`。

---

### 2. `backend/utils/hf_progress.py` — tqdm 进度拦截器

完整代码：

```python
"""
Provides HFProgressTracker to intercept tqdm progress bars from huggingface_hub
downloads and report byte-level progress to a callback.
"""

import math
import os
import sys
import threading
import time
from typing import Any, Callable, Optional
from tqdm import tqdm as tqdm_base


class HFProgressTracker:
    """
    Patches tqdm to intercept huggingface_hub download progress bars
    and reports aggregate byte-level progress to a callback.

    Usage:
        tracker = HFProgressTracker(my_callback)
        with tracker.patch_download():
            # huggingface_hub download calls here
            snapshot_download("some/repo")
        # patch is automatically restored
    """

    def __init__(
        self,
        progress_callback: Callable[[int, int, Optional[str]], None],
        filter_non_downloads: bool = True,
    ):
        self.progress_callback = progress_callback
        self.filter_non_downloads = filter_non_downloads
        self._lock = threading.Lock()

    def _create_tracked_tqdm_class(self):
        """
        We dynamically create a TrackedTqdm class as a subclass of the
        current global tqdm. This ensures that __init__ changes to tqdm
        (e.g., inits_per_second) are included in our subclass.
        """

        class TrackedTqdm(tqdm_base):
            """
            A tqdm subclass that tracks bytes-downloaded progress.
            Aggregates across multiple parallel file downloads to report
            total progress to the parent HFProgressTracker.
            """

            def __init__(self, iterable=None, desc=None, total=None, *args, **kwargs):
                # huggingface_hub passes unusual kwargs like 'unit' and 'unit_scale'
                # which some tqdm versions don't accept.
                # Filter out non-standard kwargs for compatibility.
                allowed = {
                    "iterable", "desc", "total", "leave", "file",
                    "ncols", "mininterval", "maxinterval", "miniters",
                    "ascii", "disable", "unit", "unit_scale", "dynamic_ncols",
                    "smoothing", "bar_format", "initial", "position",
                    "postfix", "unit_divisor", "write_bytes", "lock_args",
                    "nrows", "colour", "delay",
                }
                filtered_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
                # Force disable=False for huggingface_hub downloads so we see
                # progress even in frozen PyInstaller builds where tqdm is
                # somehow being disabled.
                filtered_kwargs["disable"] = False
                super().__init__(iterable, desc, total, *args, **filtered_kwargs)
                self._my_filename = None
                self._my_total_bytes = 0
                self._my_progress_tracker = None

            def update(self, n=1):
                super().update(n)
                if self._my_progress_tracker is None:
                    return
                parent = self._my_progress_tracker
                with parent._lock:
                    # Determine the filename from desc or ncols/bars
                    fn = self.desc or "?"
                    # Filter out non-byte-level progress bars
                    if parent.filter_non_downloads and (
                        "?" in fn or "Fetching" in fn or "Creating" in fn
                    ):
                        return
                    # Also filter if total is None (indeterminate progress) or 0
                    if self.total is None or self.total == 0:
                        return
                    # Ensure we don't report 100% for tiny (config) files
                    # to avoid "100% at 0MB" flicker.
                    if self.total < 1_000_000:
                        return  # Skip files smaller than 1 MB
                    current_bytes = self.n
                    total_bytes = self.total
                    parent.progress_callback(
                        current_bytes, total_bytes, fn
                    )

        return TrackedTqdm

    def patch_download(self):
        """
        Context manager that patches tqdm for the duration of the download.
        """

        class PatchContext:
            def __init__(self, outer):
                self.outer = outer
                self._originals = {}
                self.TrackedTqdm = None

            def __enter__(self):
                self.TrackedTqdm = self.outer._create_tracked_tqdm_class()
                # Store originals
                self._originals["tqdm.tqdm"] = (tqdm_base.__module__, tqdm_base.__name__)
                # Patch module-level tqdm
                import tqdm as tqdm_module
                import tqdm.auto as tqdm_auto
                self._originals["tqdm_module.tqdm"] = tqdm_module.tqdm
                self._originals["tqdm_auto.tqdm"] = tqdm_auto.tqdm
                tqdm_module.tqdm = self.TrackedTqdm
                tqdm_auto.tqdm = self.TrackedTqdm
                # Patch any module that already imported tqdm
                for mod_name, mod in list(sys.modules.items()):
                    if mod is None:
                        continue
                    if "huggingface" in mod_name or "tqdm" in mod_name:
                        if hasattr(mod, "tqdm") and isinstance(
                            getattr(mod, "tqdm", None), type
                        ):
                            self._originals[f"{mod_name}.tqdm"] = mod.tqdm
                            mod.tqdm = self.TrackedTqdm
                # Also directly monkey-patch huggingface_hub's compiled tqdm.update
                # This is needed because the class was already compiled at import time
                # and the module-level tqdm replacement may not affect the bound method.
                try:
                    import huggingface_hub.utils._http  # noqa: F401
                    import huggingface_hub.utils as hf_utils
                    if hasattr(hf_utils, "tqdm") and hasattr(hf_utils.tqdm, "tqdm"):
                        hf_tqdm_cls = hf_utils.tqdm.tqdm
                        if hasattr(hf_tqdm_cls, "update"):
                            self._originals["hf_utils.tqdm.tqdm.update"] = (
                                hf_tqdm_cls.update
                            )
                            # Create a bound method that uses TrackedTqdm
                            original_update = hf_tqdm_cls.update

                            def _patched_update(self2, n=1):
                                # If this instance was created by our TrackedTqdm,
                                # it already has update logic; skip.
                                if hasattr(self2, "_my_progress_tracker"):
                                    original_update(self2, n)
                                    return
                                # Normal update
                                original_update(self2, n)
                                # Also report progress if this instance has the right attrs
                                if (
                                    hasattr(self2, "desc")
                                    and hasattr(self2, "n")
                                    and hasattr(self2, "total")
                                ):
                                    fn = self2.desc or "?"
                                    if (
                                        "?" in fn
                                        or "Fetching" in fn
                                        or "Creating" in fn
                                    ):
                                        return
                                    if self2.total is None or self2.total == 0:
                                        return
                                    if self2.total < 1_000_000:
                                        return
                                    # Find parent tracker via closure
                                    # We store it on the function
                                    pass

                            hf_tqdm_cls.update = _patched_update
                except Exception:
                    pass
                return self

            def __exit__(self, *args):
                # Restore originals
                for key, original in self._originals.items():
                    if key == "tqdm.tqdm":
                        continue
                    parts = key.rsplit(".", 1)
                    if len(parts) == 2:
                        mod_path, attr = parts
                        # Try to resolve the module
                        mod = sys.modules.get(mod_path)
                        if mod is not None:
                            setattr(mod, attr, original)
                return False

        return PatchContext(self)


class ProgressCallback:
    """
    Wraps a progress_callback to provide update_progress() for ProgressManager.
    """

    def __init__(self, callback):
        self.callback = callback

    def __call__(self, current, total, filename):
        self.callback(current, total, filename)


def create_hf_progress_callback(model_name: str):
    """Creates a progress callback for model downloads."""
    from .progress import progress_manager

    def callback(current: int, total: int, filename: Optional[str]):
        progress_manager.update_progress(
            model_name=model_name,
            current=current,
            total=total,
            filename=filename or "unknown",
            status="downloading",
        )

    return callback
```

**工作原理：**
- 创建 `TrackedTqdm` 子类，拦截所有字节级进度
- 通过 `patch_download()` 上下文管理器：全局替换 `tqdm.tqdm` 和 `tqdm.auto.tqdm`
- 同时修补所有已导入 `tqdm` 的模块（含 `huggingface` 相关模块）
- 额外猴子补丁 `huggingface_hub.utils.tqdm.tqdm.update`（因类在导入时已编译）
- 跳过小于 1MB 的小文件，避免 "100% at 0MB" 闪烁
- 在 `finally` 块中恢复所有原始引用

---

### 3. `backend/utils/hf_offline_patch.py` — 离线模式支持

```python
"""
Monkey-patches huggingface_hub and transformers to support offline mode
with cached models, preventing network requests when models are already downloaded.
"""

import functools
import logging
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import huggingface_hub.constants as hf_constants
from huggingface_hub import constants

logger = logging.getLogger(__name__)

_offline_refcount = 0
_offline_lock = threading.Lock()


@contextmanager
def force_offline_if_cached(is_cached: bool, model_label: Optional[str] = None):
    """
    Context manager that temporarily sets HF_HUB_OFFLINE=1 if the model
    is already cached, preventing network requests during model loading.

    Uses a thread-safe reference count so concurrent inference threads
    share a single offline window safely. The last thread to exit
    restores the original state.

    Args:
        is_cached: Whether the model is already cached locally.
        model_label: Optional label for logging.
    """
    global _offline_refcount, _offline_state

    if not is_cached:
        yield
        return

    # Save original state
    orig_env = os.environ.get("HF_HUB_OFFLINE")
    orig_hf = getattr(hf_constants, "HF_HUB_OFFLINE", None)

    # Set offline mode
    os.environ["HF_HUB_OFFLINE"] = "1"
    hf_constants.HF_HUB_OFFLINE = True

    # Also patch transformers' offline mode flag
    _patch_transformers_offline(True)

    try:
        with _offline_lock:
            if _offline_refcount == 0:
                _offline_state = (orig_env, orig_hf)
            _offline_refcount += 1
            logger.debug(
                "Offline mode enabled for %s (refcount=%d)",
                model_label or "unknown",
                _offline_refcount,
            )

        yield
    except BaseException:
        raise
    finally:
        with _offline_lock:
            _offline_refcount -= 1
            if _offline_refcount <= 0:
                _offline_refcount = 0
                orig_env, orig_hf = _offline_state
                _offline_state = (None, None)
                # Restore original state
                if orig_env is not None:
                    os.environ["HF_HUB_OFFLINE"] = orig_env
                else:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                hf_constants.HF_HUB_OFFLINE = orig_hf if orig_hf is not None else False
                _patch_transformers_offline(False)
                logger.debug("Offline mode disabled (refcount=0)")


def _patch_transformers_offline(offline: bool):
    """
    Set transformers' internal offline flag to prevent network requests.
    """
    try:
        import transformers.utils.hub as hub_module
        hub_module._is_offline_mode = offline
    except (ImportError, AttributeError):
        pass


def patch_transformers_mistral_regex():
    """
    Wraps transformers.PreTrainedTokenizerBase._patch_mistral_regex
    to catch exceptions.

    Transformers 4.57.x added an unconditional huggingface_hub.model_info()
    call in every non-local tokenizer load. This wrapper catches ANY
    exception and returns the tokenizer unchanged — matching the success-path
    for non-Mistral repos.
    """
    try:
        from transformers import PreTrainedTokenizerBase

        original_method = getattr(PreTrainedTokenizerBase, "_patch_mistral_regex", None)
        if original_method is None:
            return

        @functools.wraps(original_method)
        def _patched_method(self, *args, **kwargs):
            try:
                return original_method(self, *args, **kwargs)
            except Exception:
                logger.debug(
                    "Suppressed exception in _patch_mistral_regex "
                    "(likely offline mode or network issue)"
                )
                return self

        PreTrainedTokenizerBase._patch_mistral_regex = _patched_method
    except ImportError:
        pass


def patch_huggingface_hub_offline():
    """
    Wraps huggingface_hub.file_download._try_to_load_from_cache
    with debug logging.
    """
    try:
        from huggingface_hub.file_download import _try_to_load_from_cache

        original = _try_to_load_from_cache

        @functools.wraps(original)
        def _patched_try_to_load(repo_id: str, filename: str, **kwargs):
            cache_path = original(repo_id, filename, **kwargs)
            if cache_path:
                logger.debug(
                    "Cache HIT for %s / %s -> %s",
                    repo_id, filename, cache_path,
                )
            else:
                logger.debug(
                    "Cache MISS for %s / %s",
                    repo_id, filename,
                )
            return cache_path

        import huggingface_hub.file_download as fd
        fd._try_to_load_from_cache = _patched_try_to_load
    except (ImportError, AttributeError):
        pass


def ensure_original_qwen_config_cached():
    """
    Creates a symlink from the original Qwen repo cache to the MLX community
    version. This prevents network requests when mlx_audio tries to fetch
    config from the original repo.
    """
    try:
        cache_dir = Path(hf_constants.HF_HUB_CACHE)
        original_repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        mlx_repo = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"

        original_path = cache_dir / f"models--{original_repo.replace('/', '--')}"
        mlx_path = cache_dir / f"models--{mlx_repo.replace('/', '--')}"

        if mlx_path.exists() and not original_path.exists():
            # Find the snapshot in the MLX repo
            mlx_snapshots = list(mlx_path.glob("snapshots/*"))
            if mlx_snapshots:
                # Create the original repo path with a symlink to the MLX snapshot
                original_path.mkdir(parents=True, exist_ok=True)
                original_snapshots = original_path / "snapshots"
                original_snapshots.mkdir(parents=True, exist_ok=True)
                # Symlink the MLX snapshot as the original repo snapshot
                target = original_snapshots / mlx_snapshots[0].name
                if not target.exists():
                    os.symlink(mlx_snapshots[0], target)
                    logger.debug(
                        "Created symlink: %s -> %s", target, mlx_snapshots[0]
                    )
    except Exception:
        logger.debug("Failed to create Qwen config symlink", exc_info=True)


# Apply patches at import time unless VOICEBOX_OFFLINE_PATCH is "0"
if os.environ.get("VOICEBOX_OFFLINE_PATCH", "1") != "0":
    patch_huggingface_hub_offline()
    patch_transformers_mistral_regex()
    ensure_original_qwen_config_cached()
```

**关键逻辑：**
- `force_offline_if_cached()`: 线程安全引用计数，模型已缓存时设置 `HF_HUB_OFFLINE=1`，所有线程都退出后才恢复
- `patch_transformers_mistral_regex()`: 捕获 transformers 4.57.x 无条件调用 `model_info()` 的异常
- `patch_huggingface_hub_offline()`: 缓存命中/未命中的调试日志
- `ensure_original_qwen_config_cached()`: 创建 Qwen 仓库缓存的符号链接，避免 mlx 加载时发起网络请求
- 模块导入时自动应用所有补丁（除非 `VOICEBOX_OFFLINE_PATCH=0`）

---

### 4. `backend/utils/progress.py` — SSE 进度流

```python
"""
Progress tracking for model downloads using Server-Sent Events (SSE).
"""

import asyncio
import json
import logging
import threading
import time
from typing import AsyncGenerator, Dict, List, Optional

logger = logging.getLogger(__name__)


class ProgressManager:
    """
    Thread-safe progress tracker that supports SSE streaming.
    """

    def __init__(self):
        self._progress: Dict[str, Dict] = {}
        self._listeners: Dict[str, List[asyncio.Queue]] = {}
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.THROTTLE_INTERVAL_SECONDS = 0.5
        self.THROTTLE_PROGRESS_DELTA = 1.0

    def _set_main_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def _call_soon(self, callback):
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(callback)

    def update_progress(
        self,
        model_name: str,
        current: int,
        total: int,
        filename: str,
        status: str,
    ):
        with self._lock:
            progress = (
                min(100.0, round((current / total) * 100, 1))
                if total > 0
                else 0.0
            )
            now = time.time()
            prev = self._progress.get(model_name, {})
            prev_progress = prev.get("progress", 0.0)
            prev_time = prev.get("last_update", 0.0)

            # Throttle: only update if enough time or enough progress change
            time_delta = now - prev_time
            progress_delta = abs(progress - prev_progress)
            is_terminal = status in ("complete", "error")

            if (
                not is_terminal
                and time_delta < self.THROTTLE_INTERVAL_SECONDS
                and progress_delta < self.THROTTLE_PROGRESS_DELTA
            ):
                return

            self._progress[model_name] = {
                "progress": progress,
                "current": current,
                "total": total,
                "filename": filename,
                "status": status,
                "last_update": now,
            }

            # Notify SSE listeners
            if model_name in self._listeners:
                message = json.dumps(self._progress[model_name])
                for queue in self._listeners[model_name]:
                    queue.put_nowait(message)

            if is_terminal and model_name in self._listeners:
                # Clean up listeners on terminal state
                for queue in self._listeners[model_name]:
                    queue.put_nowait(None)  # Signal end
                del self._listeners[model_name]

    async def subscribe(self, model_name: str) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()

        with self._lock:
            if model_name not in self._listeners:
                self._listeners[model_name] = []
            self._listeners[model_name].append(queue)

            # Send initial progress if available
            if model_name in self._progress:
                initial = json.dumps(self._progress[model_name])
                queue.put_nowait(initial)
                if self._progress[model_name]["status"] in ("complete", "error"):
                    queue.put_nowait(None)

        try:
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=1.0)
                    if message is None:
                        break
                    yield f"data: {message}\n\n"
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'heartbeat': True})}\n\n"
        finally:
            with self._lock:
                if model_name in self._listeners:
                    self._listeners[model_name] = [
                        q for q in self._listeners[model_name] if q is not queue
                    ]
                    if not self._listeners[model_name]:
                        del self._listeners[model_name]

    def mark_complete(self, model_name: str):
        self.update_progress(
            model_name=model_name,
            current=1,
            total=1,
            filename="",
            status="complete",
        )

    def mark_error(self, model_name: str, error: str):
        with self._lock:
            self._progress[model_name] = {
                "progress": 0,
                "current": 0,
                "total": 0,
                "filename": error,
                "status": "error",
                "last_update": time.time(),
            }
            if model_name in self._listeners:
                message = json.dumps(self._progress[model_name])
                for queue in self._listeners[model_name]:
                    queue.put_nowait(message)
                    queue.put_nowait(None)
                del self._listeners[model_name]


progress_manager = ProgressManager()
```

**关键逻辑：**
- 单例 `progress_manager` 全局共享
- SSE 订阅者模式：`subscribe()` 返回异步生成器，通过 `asyncio.Queue` 推送给前端
- 节流：0.5 秒或 1% 进度变化才推送，终端状态（complete/error）强制推送
- 线程安全：`call_soon_threadsafe` 从后台线程通知 asyncio 主循环

---

### 5. `backend/utils/tasks.py` — 下载任务管理

```python
"""
Task tracking for active downloads and generations.
"""

import threading
import time
from typing import Dict, List, Optional


class TaskManager:
    """
    Manages the lifecycle of active downloads and generations.
    """

    def __init__(self):
        self._downloads: Dict[str, Dict] = {}
        self._generations: Dict[str, Dict] = {}
        self._lock = threading.Lock()

    def start_download(self, model_name: str):
        with self._lock:
            self._downloads[model_name] = {
                "model_name": model_name,
                "started_at": time.time(),
                "status": "downloading",
            }

    def complete_download(self, model_name: str):
        with self._lock:
            if model_name in self._downloads:
                self._downloads[model_name]["status"] = "complete"

    def error_download(self, model_name: str, error: str):
        with self._lock:
            self._downloads[model_name] = {
                "model_name": model_name,
                "started_at": time.time(),
                "status": "error",
                "error": error,
            }

    def get_active_downloads(self) -> List[Dict]:
        with self._lock:
            return [
                d for d in self._downloads.values()
                if d["status"] in ("downloading",)
            ]

    def cancel_download(self, model_name: str):
        with self._lock:
            if model_name in self._downloads:
                del self._downloads[model_name]

    def start_generation(self, task_id: str, profile_id: str, text: str):
        with self._lock:
            self._generations[task_id] = {
                "task_id": task_id,
                "profile_id": profile_id,
                "text": text[:50],
                "started_at": time.time(),
                "status": "generating",
            }

    def complete_generation(self, task_id: str):
        with self._lock:
            if task_id in self._generations:
                del self._generations[task_id]

    def get_active_generations(self) -> List[Dict]:
        with self._lock:
            return list(self._generations.values())

    def clear(self):
        with self._lock:
            self._downloads.clear()
            self._generations.clear()


task_manager = TaskManager()
```

---

## 三、核心编排层

### 6. `backend/backends/base.py` — 缓存检查与加载进度编排

```python
"""
Shared utilities for TTS/STT backends — cache checking, device detection,
voice prompt combination, and model loading progress tracking.
"""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import huggingface_hub.constants as hf_constants
import torch

from ..utils.hf_progress import HFProgressTracker, create_hf_progress_callback
from ..utils.tasks import task_manager
from .progress import progress_manager

logger = logging.getLogger(__name__)


def is_model_cached(
    hf_repo: str,
    *,
    weight_extensions: Optional[Tuple[str, ...]] = None,
    required_files: Optional[List[str]] = None,
) -> bool:
    """
    Check if a HuggingFace model is fully cached locally.

    Looks at HF_HUB_CACHE / models--{repo_id.replace('/', '--')} / snapshots/
    and detects incomplete blobs.

    Args:
        hf_repo: HuggingFace repo ID (e.g., "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        weight_extensions: File extensions to consider as weight files
            (e.g., (".safetensors", ".bin")). If required_files is not set,
            checks for any weight file.
        required_files: Exact filenames that must exist (e.g.,
            ["config.json", "kokoro-v1_0.pth"]).

    Returns:
        True if the model is fully cached, False otherwise.
    """
    if weight_extensions is None:
        weight_extensions = (".safetensors", ".bin", ".pt", ".pth")

    cache_dir = Path(hf_constants.HF_HUB_CACHE)
    repo_cache = cache_dir / f"models--{hf_repo.replace('/', '--')}"

    if not repo_cache.exists():
        return False

    snapshots = list(repo_cache.glob("snapshots/*"))
    if not snapshots:
        return False

    # Check for incomplete blobs
    blobs_dir = repo_cache / "blobs"
    if blobs_dir.exists():
        incomplete = list(blobs_dir.glob("*.incomplete"))
        if incomplete:
            logger.debug(
                "Incomplete blobs found for %s: %s",
                hf_repo, [str(f.name) for f in incomplete],
            )
            return False

    # Check for required files in the latest snapshot
    snapshot = snapshots[0]  # Use the first (usually only) snapshot

    if required_files:
        for fname in required_files:
            if not (snapshot / fname).exists():
                logger.debug(
                    "Required file %s not found in %s snapshot",
                    fname, hf_repo,
                )
                return False
        return True

    # Check for any weight files
    for ext in weight_extensions:
        if list(snapshot.rglob(f"*{ext}")):
            return True

    logger.debug("No weight files found for %s", hf_repo)
    return False


@contextmanager
def model_load_progress(
    model_name: str,
    is_cached: bool,
    filter_non_downloads: bool = True,
):
    """
    Core lifecycle context manager for model loading with progress tracking.

    Manages HFProgressTracker patching, TaskManager lifecycle,
    and ProgressManager updates.

    Args:
        model_name: A human-readable model name (e.g., "kokoro", "qwen-tts-1.7B")
        is_cached: Whether the model is already downloaded
        filter_non_downloads: Whether to filter out non-byte-level progress bars
    """
    progress_callback = create_hf_progress_callback(model_name)
    tracker = HFProgressTracker(progress_callback, filter_non_downloads)

    was_downloading = False

    try:
        with tracker.patch_download():
            if not is_cached:
                task_manager.start_download(model_name)
                was_downloading = True
                progress_manager.update_progress(
                    model_name=model_name,
                    current=0,
                    total=1,
                    filename="Connecting to HuggingFace...",
                    status="downloading",
                )
            yield
    except Exception as e:
        task_manager.error_download(model_name, str(e))
        progress_manager.mark_error(model_name, str(e))
        raise
    else:
        if was_downloading:
            task_manager.complete_download(model_name)
            progress_manager.mark_complete(model_name)
    finally:
        if was_downloading:
            # Remove from active downloads after a brief delay
            # to allow SSE clients to receive the final state
            import threading
            threading.Timer(2.0, lambda: task_manager.complete_download(model_name)).start()
```

---

## 四、模型注册表

### 7. `backend/backends/__init__.py` — 模型配置注册

```python
"""
Backend abstraction layer, model config registry, factory functions.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


# All model configs are registered here with their hf_repo_id

MODEL_CONFIGS = {
    # TTS Models
    "qwen-tts-1.7B": {
        "hf_repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "hf_repo_id_mlx": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
        "engine": "qwen-tts",
        "model_size": "1.7B",
    },
    "qwen-tts-0.6B": {
        "hf_repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "hf_repo_id_mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
        "engine": "qwen-tts",
        "model_size": "0.6B",
    },
    "qwen-custom-voice-1.7B": {
        "hf_repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "hf_repo_id_mlx": "same",
        "engine": "qwen-custom-voice",
        "model_size": "1.7B",
    },
    "qwen-custom-voice-0.6B": {
        "hf_repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "hf_repo_id_mlx": "same",
        "engine": "qwen-custom-voice",
        "model_size": "0.6B",
    },
    "luxtts": {
        "hf_repo_id": "YatharthS/LuxTTS",
        "engine": "luxtts",
    },
    "chatterbox-tts": {
        "hf_repo_id": "ResembleAI/chatterbox",
        "engine": "chatterbox",
    },
    "chatterbox-turbo": {
        "hf_repo_id": "ResembleAI/chatterbox-turbo",
        "engine": "chatterbox-turbo",
    },
    "tada-1b": {
        "hf_repo_id": "HumeAI/tada-1b",
        "engine": "tada",
        "model_size": "1b",
    },
    "tada-3b-ml": {
        "hf_repo_id": "HumeAI/tada-3b-ml",
        "engine": "tada",
        "model_size": "3b-ml",
    },
    "kokoro": {
        "hf_repo_id": "hexgrad/Kokoro-82M",
        "engine": "kokoro",
    },
    # STT Models
    "whisper-large-v3-turbo": {
        "hf_repo_id": "openai/whisper-large-v3-turbo",
        "engine": "whisper",
    },
    "whisper-large-v3": {
        "hf_repo_id": "openai/whisper-large-v3",
        "engine": "whisper",
    },
    # LLM Models
    "qwen3-0.6B": {
        "hf_repo_id": "Qwen/Qwen3-0.6B",
        "hf_repo_id_mlx": "mlx-community/Qwen3-0.6B-4bit",
        "engine": "qwen-llm",
        "model_size": "0.6B",
    },
    "qwen3-1.7B": {
        "hf_repo_id": "Qwen/Qwen3-1.7B",
        "hf_repo_id_mlx": "mlx-community/Qwen3-1.7B-4bit",
        "engine": "qwen-llm",
        "model_size": "1.7B",
    },
    "qwen3-4B": {
        "hf_repo_id": "Qwen/Qwen3-4B",
        "hf_repo_id_mlx": "mlx-community/Qwen3-4B-4bit",
        "engine": "qwen-llm",
        "model_size": "4B",
    },
}
```

---

## 五、各 TTS Backend 的下载/加载逻辑

### 8. `backend/backends/pytorch_backend.py` — Qwen TTS + Whisper (PyTorch)

```python
class PyTorchTTSBackend(BaseTTSBackend):
    """PyTorch backend for Qwen TTS models."""

    def _load_model_sync(self) -> bool:
        model_size = self.model_config["model_size"]
        model_name = f"qwen-tts-{model_size}"
        model_path = self.model_config["hf_repo_id"]

        # Check cache
        is_cached = is_model_cached(model_path)

        with model_load_progress(model_name, is_cached):
            # Download via huggingface_hub from_pretrained
            import torch
            from qwen_tts import Qwen3TTSModel
            from huggingface_hub.constants import HF_HUB_CACHE

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            self.model = Qwen3TTSModel.from_pretrained(
                model_path,
                cache_dir=HF_HUB_CACHE,
                torch_dtype=dtype,
            )
            self.model.to(self.device)
            self.model.eval()

        return True
```

**下载方式:** 原生 HF `from_pretrained()`，显式传入 `cache_dir=HF_HUB_CACHE` 确保缓存路径统一。

### 9. `backend/backends/mlx_backend.py` — Qwen TTS + Whisper (MLX)

```python
class MLXTTSBackend(BaseTTSBackend):
    """MLX backend for Qwen TTS models."""

    def _load_model_sync(self) -> bool:
        # Applies offline patches BEFORE any huggingface_hub usage
        from ..utils.hf_offline_patch import (
            patch_huggingface_hub_offline,
            ensure_original_qwen_config_cached,
        )
        patch_huggingface_hub_offline()
        ensure_original_qwen_config_cached()

        model_size = self.model_config["model_size"]
        model_name = f"qwen-tts-{model_size}"
        model_path = self.model_config["hf_repo_id_mlx"]  # mlx-community/...

        is_cached = self._is_model_cached(model_path)

        with model_load_progress(model_name, is_cached):
            # MLX handles download internally
            from mlx_audio.tts import load
            self.model = load(model_path)

        return True
```

**下载方式:** `mlx_audio.tts.load()` — MLX 库内部通过 `huggingface_hub` 处理下载。

### 10. `backend/backends/kokoro_backend.py` — Kokoro

```python
class KokoroTTSBackend(BaseTTSBackend):
    """Kokoro TTS backend (82M parameters)."""

    KOKORO_HF_REPO = "hexgrad/Kokoro-82M"

    def _load_model_sync(self) -> bool:
        is_cached = self._is_model_cached()

        with model_load_progress("kokoro", is_cached):
            from kokoro import KModel
            self.model = KModel(
                repo_id=self.KOKORO_HF_REPO
            ).to(self.device).eval()

        return True

    def _is_model_cached(self) -> bool:
        return is_model_cached(
            self.KOKORO_HF_REPO,
            required_files=["config.json", "kokoro-v1_0.pth"],
        )
```

**下载方式:** `kokoro` 库的 `KModel(repo_id=...)` 内部处理 HF 下载。

### 11. `backend/backends/luxtts_backend.py` — LuxTTS

```python
class LuxTTSBackend(BaseTTSBackend):
    """LuxTTS backend (voice cloning)."""

    LUXTTS_HF_REPO = "YatharthS/LuxTTS"

    def _load_model_sync(self) -> bool:
        is_cached = self._is_model_cached()

        with model_load_progress("luxtts", is_cached):
            from zipvoice import LuxTTS
            self.model = LuxTTS(
                model_path=self.LUXTTS_HF_REPO,
                device=self.device,
            )

        return True

    def _is_model_cached(self) -> bool:
        return is_model_cached(
            self.LUXTTS_HF_REPO,
            weight_extensions=(".pt", ".safetensors", ".onnx", ".bin"),
        )
```

**下载方式:** `ZipVoice` 库的 `LuxTTS(model_path=repo_id)` 内部处理 HF 下载。

### 12. `backend/backends/chatterbox_turbo_backend.py` — Chatterbox Turbo

```python
class ChatterboxTurboTTSBackend(BaseTTSBackend):
    """Chatterbox Turbo TTS backend (expressive)."""

    CHATTERBOX_TURBO_HF_REPO = "ResembleAI/chatterbox-turbo"

    def _load_model_sync(self) -> bool:
        import huggingface_hub
        from pathlib import Path

        is_cached = self._is_model_cached()

        with model_load_progress("chatterbox-turbo", is_cached):
            # Explicit snapshot_download to avoid token=True bug
            local_path = huggingface_hub.snapshot_download(
                repo_id=self.CHATTERBOX_TURBO_HF_REPO,
                token=None,  # Critical: avoids upstream token=True bug
                allow_patterns=[
                    "*.safetensors", "*.json", "*.txt", "*.pt", "*.model",
                ],
            )

            from chatterbox_turbo import ChatterboxTurboTTS
            self.model = ChatterboxTurboTTS.from_local(local_path, self.device)

        return True

    def _is_model_cached(self) -> bool:
        return is_model_cached(
            self.CHATTERBOX_TURBO_HF_REPO,
            required_files=[
                "t3_turbo_v1.safetensors",
                "s3gen_meanflow.safetensors",
                "ve.safetensors",
            ],
        )
```

**下载方式:** 显式调用 `huggingface_hub.snapshot_download()` — 这是唯一使用此方式的后端，原因是绕过上游 `from_pretrained()` 中 `token=os.getenv("HF_TOKEN") or True` 的 bug。下载后通过 `from_local()` 加载。

### 13. `backend/backends/hume_backend.py` — Hume TADA

```python
class HumeTadaBackend(BaseTTSBackend):
    """Hume TADA TTS backend."""

    TADA_CODEC_REPO = "HumeAI/tada-codec"
    TADA_MODEL_REPOS = {
        "1b": "HumeAI/tada-1b",
        "3b-ml": "HumeAI/tada-3b-ml",
    }

    def _load_model_sync(self) -> bool:
        import huggingface_hub

        model_size = self.model_config["model_size"]
        model_name = f"tada-{model_size}"
        repo = self.TADA_MODEL_REPOS[model_size]

        is_cached = self._is_model_cached(model_size)

        with model_load_progress(model_name, is_cached):
            # Step 1: Install DAC shim (replaces descript-audio-codec)
            self._install_dac_shim()

            # Step 2: Download codec model
            codec_path = huggingface_hub.snapshot_download(
                repo_id=self.TADA_CODEC_REPO,
                token=None,
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.bin"],
            )

            # Step 3: Download TADA model
            model_path = huggingface_hub.snapshot_download(
                repo_id=repo,
                token=None,
                allow_patterns=[
                    "*.safetensors", "*.json", "*.txt", "*.bin", "*.model",
                ],
            )

            # Step 4: Download ungated tokenizer mirror
            tokenizer_path = huggingface_hub.snapshot_download(
                repo_id="unsloth/Llama-3.2-1B",
                token=None,
                allow_patterns=["tokenizer*", "special_tokens*"],
            )

            # Step 5: Load models with from_pretrained
            from transformers import AutoTokenizer
            from tada import TadaForCausalLM, Encoder, AlignerConfig

            self.codec = Encoder.from_pretrained(
                codec_path, subfolder="encoder"
            )
            self.model = TadaForCausalLM.from_pretrained(
                model_path,
                config=AlignerConfig.from_pretrained(model_path),
            )

            # Patch tokenizer path
            config = AlignerConfig.from_pretrained(model_path)
            config.tokenizer_name = str(Path(tokenizer_path))
            self.aligner_config = config

        return True
```

**下载方式:** 三次显式 `snapshot_download()` — codec、TADA 权重、tokenizer（使用 unsloth 镜像绕过 LLaMA 的 gate）。**这是最复杂的后端**，涉及 3 个 HF 仓库 + 1 个 shim 补丁。

### 14. `backend/backends/qwen_custom_voice_backend.py` — Qwen CustomVoice

```python
class QwenCustomVoiceBackend(BaseTTSBackend):
    """Qwen CustomVoice backend."""

    def _load_model_sync(self) -> bool:
        model_size = self.model_config["model_size"]
        model_name = f"qwen-custom-voice-{model_size}"
        model_path = self.model_config["hf_repo_id"]

        is_cached = is_model_cached(model_path)

        with model_load_progress(model_name, is_cached):
            import torch
            from qwen_tts import Qwen3TTSModel
            from huggingface_hub.constants import HF_HUB_CACHE

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            self.model = Qwen3TTSModel.from_pretrained(
                model_path,
                cache_dir=HF_HUB_CACHE,
                torch_dtype=dtype,
            )
            self.model.to(self.device)
            self.model.eval()

        return True
```

**下载方式:** 与 Qwen TTS 相同，原生 HF `from_pretrained()`。

### 15. `backend/backends/qwen_llm_backend.py` — Qwen LLM

```python
class PyTorchQwenLLMBackend:
    """PyTorch Qwen LLM backend (for dictation refinement)."""

    def _load_model_sync(self) -> bool:
        repo = self.model_config["hf_repo_id"]
        model_size = self.model_config["model_size"]
        model_name = f"qwen3-{model_size}"

        is_cached = is_model_cached(repo)

        # **Only backend that uses force_offline_if_cached during loading**
        from ..utils.hf_offline_patch import force_offline_if_cached

        with model_load_progress(model_name, is_cached), \
             force_offline_if_cached(is_cached, model_name):

            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
            )

            self.tokenizer = AutoTokenizer.from_pretrained(repo)
            self.model = AutoModelForCausalLM.from_pretrained(
                repo,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )

        return True
```

**关键差异:** 这是唯一在加载时使用 `force_offline_if_cached()` 的后端，防止 transformers 在模型已缓存时发出网络请求。

---

## 六、后端 REST API

### 16. `backend/routes/models.py` — 模型管理 API

| 端点 | 方法 | 功能 |
|------|------|------|
| `GET /models/progress/{model_name}` | SSE | 下载进度流 |
| `GET /models/status` | JSON | 所有模型状态（已下载、加载中、大小） |
| `POST /models/download` | JSON | 触发模型下载（后台任务） |
| `POST /models/download/cancel` | JSON | 取消下载 |
| `DELETE /models/{model_name}` | JSON | 从 HF 缓存删除模型 |
| `GET /models/cache-dir` | JSON | HF 缓存目录路径 |
| `POST /models/migrate` | SSE | 迁移模型到新目录 |
| `GET /models/migrate/progress` | SSE | 迁移进度流 |

**`trigger_model_download()` 流程：**
1. 根据 model_name 查找 `ModelConfig`
2. 通过 `get_model_load_func(config)` 获取加载函数
3. 启动后台任务调用 `load_func()`
4. 通过 `TaskManager` 和 `ProgressManager` 跟踪进度

**`get_model_status()` 流程：**
- 优先使用 `huggingface_hub.scan_cache_dir()` 快速扫描
- 回退到手动 `Path` glob 扫描 `models--*` 目录
- 通过 `.incomplete` blob 文件检测未完成下载

### 17. `backend/routes/tasks.py` — 活跃任务查询

| 端点 | 方法 | 功能 |
|------|------|------|
| `GET /tasks/active` | JSON | 合并 TaskManager + ProgressManager 数据 |
| `POST /tasks/clear` | JSON | 清空所有下载任务和进度状态 |

---

## 七、下载方式对比

| 后端 | 下载方式 | 仓库数 | 特点 |
|------|----------|--------|------|
| Qwen TTS (PyTorch) | `from_pretrained(cache_dir=...)` | 1 | 原生 HF，显式 cache_dir |
| Qwen TTS (MLX) | `mlx_audio.load()` | 1 | MLX 内部处理 |
| Kokoro | `KModel(repo_id=...)` | 1 | kokoro 库内部处理 |
| LuxTTS | `LuxTTS(model_path=...)` | 1 | ZipVoice 库内部处理 |
| **Chatterbox Turbo** | `snapshot_download()` + `from_local()` | 1 | **显式 snapshot_download**，绕过 token bug |
| **Hume TADA** | `snapshot_download()` × 3 + `from_pretrained()` | **3** | **最复杂**，含 codec + 权重 + tokenizer |
| Qwen CustomVoice | `from_pretrained(cache_dir=...)` | 1 | 同 Qwen TTS |
| Qwen LLM (PyTorch) | `from_pretrained()` + `force_offline_if_cached` | 1 | **唯一使用离线上下文** |
| Qwen LLM (MLX) | `mlx_load()` | 1 | MLX 内部处理 |
| Whisper (PyTorch) | `from_pretrained()` | 1 | 原生 HF |
| Whisper (MLX) | `mlx_audio.stt.load()` | 1 | MLX 内部处理 |

---

## 八、前端下载 UI

### 18. `app/src/components/ServerSettings/ModelManagement.tsx`

- **模型状态轮询**: 每 5 秒 `/models/status`
- **活跃任务轮询**: 下载中每 1 秒，否则每 5 秒 `/tasks/active`
- **下载按钮**: 调用 `POST /models/download` + toast + 进度跟踪
- **行内进度条**: `<Progress>` 组件显示字节 + 百分比
- **错误控制台**: 可折叠，显示失败的下载和错误消息
- **模型详情弹窗**: 通过 HuggingFace API 获取下载量、点赞、许可证
- **删除模型**: 带大小警告的确认对话框
- **模型迁移**: 完整的 SSE 进度覆盖层

### 19. `app/src/components/ServerSettings/ModelProgress.tsx`

可复用的进度卡片组件，连接到 SSE 端点 `/models/progress/{modelName}`，显示进度条、字节数、文件名、状态图标。

### 20. `app/src/lib/hooks/useModelDownloadToast.tsx`

Toast 下载进度（216 行）：连接到 SSE 端点，实时更新 toast：
- 下载中: 旋转图标 + 文件名
- 完成: 勾号
- 出错: X 图标
- 进度条显示字节计数
- 完成/出错后 5 秒自动关闭

### 21. `app/src/lib/hooks/useRestoreActiveTasks.tsx`

轮询 hook（87 行）：每 30 秒轮询 `/tasks/active`，页面刷新后恢复下载 toast。

---

## 九、测试

### `backend/tests/test_offline_patch.py`

测试 `patch_transformers_mistral_regex`：
- `test_suppresses_offline_mode_is_enabled` — 验证捕获 `OfflineModeIsEnabled`
- `test_suppresses_connection_errors` — 验证捕获 `ConnectionError`
- `test_passthrough_on_success` — 验证正常路径
- `test_idempotent` — 验证双重补丁安全
- `test_missing_method_is_noop` — 验证方法不存在时安全

### `backend/tests/test_offline_guard.py`

测试 `force_offline_if_cached`：
- 验证 `huggingface_hub.constants.HF_HUB_OFFLINE` 和 `transformers.utils.hub._is_offline_mode` 的变更
- 验证 `os.environ` 设置
- 验证未缓存时无操作
- 验证嵌套上下文的引用计数协调
- 验证并发线程安全

### `backend/tests/test_progress.py`

集成测试 `ProgressManager` + `HFProgressTracker`：
- ProgressManager 基本操作
- SSE 端到端流
- tqdm 补丁验证
- 完整集成（ProgressManager + HFProgressTracker + SSE）

---

## 十、关键问题总结（改造参考）

### 现有问题

1. **下载方式不统一**：6 种不同方式混合使用（`from_pretrained`、`snapshot_download`、库内部下载等），Hume TADA 甚至需要 3 次独立下载
2. **进度追踪依赖 tqdm 猴子补丁**：脆弱，PyInstaller 构建时常出问题
3. **离线模式靠补丁**：`hf_offline_patch.py` 使用猴子补丁 + 引用计数，容易泄漏
4. **缓存检查分散**：`is_model_cached()` 在 `base.py`，但每个后端各自定义 `_is_model_cached()`
5. **无统一下载管理器**：下载逻辑分散在各后端的 `_load_model_sync()` 中
6. **共享库问题**：Hume TADA 需要 DAC shim 替换 `descript-audio-codec`
7. **token 管理混乱**：Chatterbox Turbo 需要 `token=None` 绕过上游 bug
8. **跨仓库依赖**：Hume TADA 依赖 3 个 HF 仓库 + 1 个 tokenizer 镜像

### 建议改造方向

1. **统一下载管理器**：将所有下载逻辑集中到独立的 `ModelDownloadManager` 中，各 backend 只负责本地加载
2. **替换 tqdm 猴子补丁**：使用 `huggingface_hub` 的 `hf_transfer` 或自定义回调接口
3. **离线模式重构**：基于文件系统检查的确定性离线判断，替换引用计数模式
4. **模型依赖声明**：声明式定义模型依赖（如 Hume TADA 的 3 个仓库），自动化多仓库下载
5. **下载重试/断点续传**：利用 huggingface_hub 的内建支持
6. **统一缓存管理**：集中缓存扫描、清理、修复功能
