"""External model backends — "shell models" backed by OpenAI-compatible endpoints.

One class per capability, all delegating to litellm so provider quirks
(Azure/OpenAI voice naming, retries, timeouts) stay upstream:

* ``ExternalTTSBackend``  → ``litellm.aspeech``   (audio/speech)
* ``ExternalSTTBackend``  → ``litellm.atranscription`` (audio/transcriptions)
* ``ExternalLLMBackend``  → ``litellm.acompletion`` (chat/completions),
  replacing the retired ``OpenAICompatLLMBackend``

Instances are built from an immutable ``ExternalRow`` snapshot and cached by
``get_tts_backend_for_engine`` / the STT router; the service layer drops the
cache on CRUD writes (``invalidate_external_backends``), so edits to
base_url / model / voice / api_key apply to the next call without a restart.

Design: docs/superpowers/specs/2026-12-14-external-models-design.md (§4/§4.1)
"""

from __future__ import annotations

import io
import logging

import numpy as np
import soundfile as sf

from ..services.external_models import ExternalRow
from ..utils.redact import redact_url
from ..utils.transcript import TimedTranscript, TranscriptSegment, TranscriptWord
from . import DEFAULT_LLM_MAX_TOKENS, DEFAULT_LLM_TEMPERATURE
from .openai_compat_backend import _build_messages

logger = logging.getLogger(__name__)

def _litellm_model(row) -> str:
    """litellm needs a provider prefix; bare names mean the OpenAI protocol.

    ``openai/tts-1``, ``azure_tts/gpt-4o-mini-tts`` pass through; ``tts-1``
    becomes ``openai/tts-1`` (api_base still redirects to the custom server).
    """
    model = row.model.strip()
    return model if "/" in model else f"openai/{model}"


TTS_TIMEOUT_SECONDS = 120.0
STT_TIMEOUT_SECONDS = 600.0
LLM_TIMEOUT_SECONDS = 120.0


class _ExternalBackendBase:
    """Shared no-op plumbing: remote endpoints own model state."""

    def __init__(self, row: ExternalRow):
        self.row = row
        # Routes / services read ``model_size`` as the displayed label.
        self.model_size = row.model
        self._current_model_size = row.model

    def is_loaded(self) -> bool:
        """Always true — the remote server owns model state."""
        return True

    async def load_model(self, model_size: str | None = None) -> None:
        """No-op — nothing to page in from this process."""
        return

    def unload_model(self) -> None:
        """No-op — nothing to free locally."""
        return

    def _is_model_cached(self, model_size: str | None = None) -> bool:
        """Always true — the remote endpoint holds the model. Duck-typed by
        the streaming endpoint and the dub voice path."""
        return True

    def _get_model_path(self, model_size: str | None = None) -> str:
        """Echo the remote model id for pipes that need a path/identifier."""
        return self.row.model

    def _fail(self, exc: Exception) -> RuntimeError:
        return RuntimeError(
            f"External {self.row.capability} endpoint {redact_url(self.row.base_url)} "
            f"failed: {exc.__class__.__name__}: {exc}"
        )


class ExternalTTSBackend(_ExternalBackendBase):
    """TTS shell model — synthesizes through ``litellm.aspeech``."""

    MODEL_CONFIGS: list = []

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: int | None = None,
        instruct: str | None = None,
    ) -> tuple[np.ndarray, int]:
        """Return ``(audio_array, sample_rate)`` from the remote TTS model.

        ``voice_prompt`` is ignored — the external service picks voices itself
        from ``row.voice`` (omitted when empty). ``instruct`` maps to litellm's
        ``instructions``; ``language`` / ``seed`` have no OpenAI-speech mapping
        and are dropped.
        """
        import litellm

        try:
            result = await litellm.aspeech(
                model=_litellm_model(self.row),
                input=text,
                voice=self.row.voice or "alloy",  # litellm's OpenAI TTS adapter requires a voice
                api_base=self.row.base_url,
                api_key=self.row.api_key or "EMPTY",  # OpenAI SDK demands a key even for custom api_base
                response_format="wav",
                instructions=instruct or None,
                timeout=TTS_TIMEOUT_SECONDS,
            )
        except Exception as e:
            raise self._fail(e) from e
        # litellm hands back the raw HTTP body (HttpxBinaryResponseContent);
        # some provider shapes expose .audio instead — accept both.
        audio = getattr(result, "content", None) or getattr(result, "audio", None) or b""
        if not audio:
            raise RuntimeError(f"External TTS endpoint {redact_url(self.row.base_url)} returned no audio")
        data, sample_rate = sf.read(io.BytesIO(audio), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data, int(sample_rate)

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> tuple[dict, bool]:
        """No preset voices — callers are guarded by CLONING_ENGINES upstream."""
        return {}, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        reference_texts: list[str],
    ) -> tuple[np.ndarray, str]:
        """Empty combination — single-voice remote models."""
        return np.zeros(0, dtype=np.float32), ""


class ExternalSTTBackend(_ExternalBackendBase):
    """STT shell model — transcribes through ``litellm.atranscription``."""

    async def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
    ) -> str:
        """Return the transcript text; language passes through to the API."""
        import litellm

        try:
            result = await litellm.atranscription(
                model=_litellm_model(self.row),
                file=self._wav_file(audio_path),
                language=language,
                api_base=self.row.base_url,
                api_key=self.row.api_key or "EMPTY",  # OpenAI SDK demands a key even for custom api_base
                timeout=STT_TIMEOUT_SECONDS,
            )
        except Exception as e:
            raise self._fail(e) from e
        return (getattr(result, "text", None) or "").strip()

    async def transcribe_timed(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        """Verbose-JSON round-trip mapped onto ``TimedTranscript``."""
        import litellm

        granularities = ["word"] if word_timestamps else ["segment"]
        try:
            result = await litellm.atranscription(
                model=_litellm_model(self.row),
                file=self._wav_file(audio_path),
                language=language,
                api_base=self.row.base_url,
                api_key=self.row.api_key or "EMPTY",  # OpenAI SDK demands a key even for custom api_base
                response_format="verbose_json",
                timestamp_granularities=granularities,
                timeout=STT_TIMEOUT_SECONDS,
            )
        except Exception as e:
            raise self._fail(e) from e
        return _to_timed_transcript(result)

    def _wav_file(self, audio_path: str) -> io.BytesIO:
        """BytesIO plus a name hint — litellm's OpenAI adapter rejects tuples."""
        with open(audio_path, "rb") as f:
            buf = io.BytesIO(f.read())
        buf.name = "audio.wav"
        return buf


class ExternalLLMBackend(_ExternalBackendBase):
    """LLM shell model — chat through ``litellm.acompletion``.

    Drop-in replacement for ``OpenAICompatLLMBackend``: same constructor
    shape (via the row), same ``generate`` signature, same ``model_size``
    label semantics.
    """

    @classmethod
    def from_config(cls, endpoint: str, model: str, api_key: str | None = None) -> ExternalLLMBackend:
        """Build from the module-level custom-LLM config (set_llm_config)."""
        return cls(
            ExternalRow(
                id=0,
                capability="llm",
                label=None,
                base_url=endpoint,
                model=model,
                api_key=api_key,
                voice=None,
                is_default=True,
            )
        )

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        model_size: str | None = None,
        examples: list[tuple[str, str]] | None = None,
    ) -> str:
        """One non-streaming chat completion; ``model_size`` ignored."""
        import litellm

        messages = _build_messages(prompt, system, examples)
        try:
            result = await litellm.acompletion(
                model=_litellm_model(self.row),
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                api_base=self.row.base_url,
                api_key=self.row.api_key or "EMPTY",  # OpenAI SDK demands a key even for custom api_base
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except Exception as e:
            raise self._fail(e) from e
        choices = getattr(result, "choices", None) or []
        content = (choices[0].message.content if choices else None) or ""
        if not content.strip():
            raise ValueError(f"External LLM endpoint {redact_url(self.row.base_url)} returned no content")
        return content


def _to_timed_transcript(result) -> TimedTranscript:
    """Map a litellm verbose-JSON transcription onto ``TimedTranscript``."""
    as_dict = result if isinstance(result, dict) else _as_dict(result)
    text = as_dict.get("text") or ""
    segments_raw = as_dict.get("segments") or []
    words_raw = as_dict.get("words") or []
    segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(segments_raw):
        seg_d = seg if isinstance(seg, dict) else _as_dict(seg)
        segments.append(
            TranscriptSegment(
                id=idx,
                start=float(seg_d.get("start") or 0.0),
                end=float(seg_d.get("end") or 0.0),
                text=seg_d.get("text") or "",
                words=None,
            )
        )
    # Attach word timestamps to the segment they fall inside, mirroring the
    # whisper backends' nested-words layout.
    if words_raw and segments:
        for w in words_raw:
            w_d = w if isinstance(w, dict) else _as_dict(w)
            word = TranscriptWord(
                word=w_d.get("word") or "",
                start=float(w_d.get("start") or 0.0),
                end=float(w_d.get("end") or 0.0),
            )
            target = segments[-1]
            for seg in segments:
                if seg.start <= word.start <= seg.end:
                    target = seg
                    break
            target.words = list(target.words or []) + [word]
    duration = as_dict.get("duration")
    return TimedTranscript(
        text=text,
        segments=segments,
        language=as_dict.get("language"),
        duration=float(duration) if duration is not None else None,
    )


def _as_dict(obj) -> dict:
    """Best-effort dict view of a litellm response object."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(vars(obj)) if hasattr(obj, "__dict__") else {}
