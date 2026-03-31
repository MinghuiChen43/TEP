import logging
import os
import random
import re
import time
from threading import Lock
from typing import List, Optional, Union

import diskcache as dc
import litellm

from textgrad.engine_experimental.base import EngineLM, cached

from .engine_utils import open_ai_like_formatting

OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
_LLM_CALL_LOCK = Lock()
_LAST_LLM_CALL_TS = 0.0


def _safe_int(value: Optional[Union[int, str]], default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _safe_float(value: Optional[Union[float, str]], default: float) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _safe_optional_int(value: Optional[Union[int, str]]) -> Optional[int]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except Exception:
        return None


def _is_truthy_env(var_name: str, default: str = "0") -> bool:
    return str(os.getenv(var_name, default)).strip().lower() in {"1", "true", "yes", "on"}


def _iter_exception_chain(err: Exception):
    seen = set()
    cur = err
    while cur is not None and id(cur) not in seen:
        yield cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__


def _is_retryable_llm_error(err: Exception) -> bool:
    for current in _iter_exception_chain(err):
        name = type(current).__name__.lower()
        if any(
            token in name
            for token in (
                "ratelimit",
                "routerratelimit",
                "timeout",
                "serviceunavailable",
                "apiconnection",
                "apierror",
            )
        ):
            return True

        status_code = getattr(current, "status_code", None)
        try:
            if status_code is not None and int(status_code) in {408, 409, 429, 500, 502, 503, 504}:
                return True
        except Exception:
            pass

        response = getattr(current, "response", None)
        if response is not None:
            status = getattr(response, "status_code", None)
            try:
                if status is not None and int(status) in {408, 409, 429, 500, 502, 503, 504}:
                    return True
            except Exception:
                pass

        text = str(current).lower()
        if any(
            token in text
            for token in (
                "too many requests",
                "temporarily rate-limited",
                "rate limit",
                '"code":429',
                "retry_after_seconds",
                "connection reset",
                "service unavailable",
                "request timed out",
            )
        ):
            return True

    return False


def _extract_retry_after_seconds(err: Exception) -> Optional[float]:
    for current in _iter_exception_chain(err):
        for attr in ("retry_after_seconds", "retry_after"):
            val = getattr(current, attr, None)
            if val is not None:
                try:
                    parsed = float(val)
                    if parsed >= 0:
                        return parsed
                except Exception:
                    pass

        response = getattr(current, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if headers:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after:
                try:
                    parsed = float(retry_after)
                    if parsed >= 0:
                        return parsed
                except Exception:
                    pass

        text = str(current)
        match = re.search(r"retry_after_seconds\"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text)
        if match:
            try:
                return float(match.group(1))
            except Exception:
                pass
    return None


def _extract_status_code(err: Exception) -> Optional[int]:
    for current in _iter_exception_chain(err):
        candidates = [
            getattr(current, "status_code", None),
            getattr(getattr(current, "response", None), "status_code", None),
        ]
        for candidate in candidates:
            if candidate is None:
                continue
            try:
                return int(candidate)
            except Exception:
                pass
    return None


def _extract_affordable_max_tokens(err: Exception) -> Optional[int]:
    for current in _iter_exception_chain(err):
        text = str(current)
        if not text:
            continue
        match = re.search(r"can only afford\s+([0-9]+)", text, flags=re.IGNORECASE)
        if not match:
            continue
        try:
            affordable = int(match.group(1))
            if affordable > 0:
                return affordable
        except Exception:
            pass
    return None


def _retry_delay_seconds(err: Exception, attempt: int, base_seconds: float, max_seconds: float) -> float:
    hinted = _extract_retry_after_seconds(err)
    exp_backoff = min(max_seconds, max(0.0, base_seconds) * (2 ** max(0, attempt)))
    delay = max(exp_backoff, hinted or 0.0)
    jitter = random.uniform(0.0, min(1.0, max(0.0, base_seconds)))
    return min(max_seconds, delay + jitter)


def _respect_min_request_interval(min_interval_seconds: float) -> None:
    if min_interval_seconds <= 0:
        return
    global _LAST_LLM_CALL_TS
    with _LLM_CALL_LOCK:
        now = time.perf_counter()
        wait_seconds = min_interval_seconds - (now - _LAST_LLM_CALL_TS)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        _LAST_LLM_CALL_TS = time.perf_counter()


def _apply_openrouter_defaults(request_kwargs: dict) -> dict:
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        return request_kwargs

    request_kwargs.setdefault("api_key", openrouter_key)
    api_base = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE)
    request_kwargs.setdefault("api_base", api_base)

    model = request_kwargs.get("model")
    if (
        isinstance(model, str)
        and "openrouter.ai" in api_base
        and model.startswith("anthropic/")
    ):
        request_kwargs["model"] = f"openrouter/{model}"

    headers = {
        key: value
        for key, value in {
            "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER"),
            "X-Title": os.getenv("OPENROUTER_X_TITLE"),
        }.items()
        if value
    }
    if headers:
        existing = request_kwargs.get("additional_headers") or {}
        request_kwargs["additional_headers"] = {**headers, **existing}
    return request_kwargs


def _extract_text(response: object) -> str:
    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choices = getattr(response, "choices", None)
    if choices:
        first = choices[0]
        message = getattr(first, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content is not None:
                return content
    raise ValueError("Unexpected LiteLLM response format")


class LiteLLMEngine(EngineLM):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = True,
        cache: Union[dc.Cache, bool] = False,
        default_max_tokens: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_base_seconds: Optional[float] = None,
        retry_max_seconds: Optional[float] = None,
        min_interval_seconds: Optional[float] = None,
    ):
        super().__init__(
            model_string=model_string,
            system_prompt=system_prompt,
            is_multimodal=is_multimodal,
            cache=cache,
        )

        self.max_retries = max(
            0,
            _safe_int(
                max_retries if max_retries is not None else os.getenv("TEP_LLM_MAX_RETRIES"),
                6,
            ),
        )
        self.retry_base_seconds = max(
            0.0,
            _safe_float(
                retry_base_seconds
                if retry_base_seconds is not None
                else os.getenv("TEP_LLM_RETRY_BASE_SECONDS"),
                2.0,
            ),
        )
        self.retry_max_seconds = max(
            self.retry_base_seconds,
            _safe_float(
                retry_max_seconds
                if retry_max_seconds is not None
                else os.getenv("TEP_LLM_RETRY_MAX_SECONDS"),
                60.0,
            ),
        )
        self.min_interval_seconds = max(
            0.0,
            _safe_float(
                min_interval_seconds
                if min_interval_seconds is not None
                else os.getenv("TEP_LLM_MIN_INTERVAL_SECONDS"),
                0.0,
            ),
        )
        resolved_default_max_tokens = _safe_optional_int(
            default_max_tokens
            if default_max_tokens is not None
            else os.getenv("TEP_LLM_MAX_TOKENS")
        )
        self.default_max_tokens = (
            max(1, int(resolved_default_max_tokens))
            if resolved_default_max_tokens is not None
            else None
        )

        if _is_truthy_env("TEP_LLM_SUPPRESS_LITELLM_BANNER", "1"):
            try:
                litellm.suppress_debug_info = True
            except Exception:
                pass

    def lite_llm_generate(
        self,
        content,
        system_prompt=None,
        *,
        temperature=0,
        max_tokens=None,
        top_p=0.99,
        **kwargs,
    ) -> str:
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        resolved_max_tokens = _safe_optional_int(
            max_tokens if max_tokens is not None else self.default_max_tokens
        )
        if resolved_max_tokens is not None:
            resolved_max_tokens = max(1, int(resolved_max_tokens))
        request_kwargs = {
            "model": self.model_string,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
        }
        timeout_seconds = _safe_float(os.getenv("TEP_LLM_TIMEOUT_SECONDS"), 0.0)
        if timeout_seconds > 0:
            request_kwargs["timeout"] = timeout_seconds
            request_kwargs["request_timeout"] = timeout_seconds
        if resolved_max_tokens is not None:
            request_kwargs["max_tokens"] = resolved_max_tokens
        request_kwargs.update(kwargs)
        request_kwargs = _apply_openrouter_defaults(request_kwargs)

        for attempt in range(self.max_retries + 1):
            try:
                _respect_min_request_interval(self.min_interval_seconds)
                response = litellm.completion(**request_kwargs)
                return _extract_text(response)
            except Exception as err:
                affordable_tokens = _extract_affordable_max_tokens(err)
                if affordable_tokens is not None:
                    current_max_tokens = _safe_optional_int(request_kwargs.get("max_tokens"))
                    if current_max_tokens is None:
                        request_kwargs["max_tokens"] = affordable_tokens
                        logging.getLogger(__name__).warning(
                            "Setting LiteLLM max_tokens to %d after credit-limit response.",
                            affordable_tokens,
                        )
                        continue
                    adjusted_max_tokens = min(current_max_tokens, affordable_tokens)
                    if adjusted_max_tokens < current_max_tokens:
                        request_kwargs["max_tokens"] = adjusted_max_tokens
                        logging.getLogger(__name__).warning(
                            "Lowering LiteLLM max_tokens from %d to %d after credit-limit response.",
                            current_max_tokens,
                            adjusted_max_tokens,
                        )
                        continue

                if _extract_status_code(err) == 402:
                    raise
                if (not _is_retryable_llm_error(err)) or attempt >= self.max_retries:
                    raise
                wait_seconds = _retry_delay_seconds(
                    err,
                    attempt=attempt,
                    base_seconds=self.retry_base_seconds,
                    max_seconds=self.retry_max_seconds,
                )
                logging.getLogger(__name__).warning(
                    "Retryable LiteLLM error (%s). Retrying in %.1fs (%d/%d).",
                    type(err).__name__,
                    wait_seconds,
                    attempt + 1,
                    self.max_retries,
                )
                if wait_seconds > 0:
                    time.sleep(wait_seconds)

        raise RuntimeError("LLM call failed before receiving a response.")

    @cached
    def _generate_from_single_prompt(
        self,
        content: str,
        system_prompt: str = None,
        temperature=0,
        max_tokens=None,
        top_p=0.99,
    ):
        return self.lite_llm_generate(
            content,
            system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )

    @cached
    def _generate_from_multiple_input(
        self,
        content: List[Union[str, bytes]],
        system_prompt=None,
        temperature=0,
        max_tokens=None,
        top_p=0.99,
    ):
        formatted_content = open_ai_like_formatting(content)

        return self.lite_llm_generate(
            formatted_content,
            system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )

    def __call__(self, content, **kwargs):
        return self.generate(content, **kwargs)


