import inspect
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def setup_logger(
    name: str = "tep",
    log_level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Small, dependency-free logger setup.

    If `log_file` is set, logs to both stdout and the file.
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.propagate = False

    if getattr(logger, "_tep_configured", False):
        return logger

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s", datefmt="%m-%d %H:%M:%S"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger._tep_configured = True  # type: ignore[attr-defined]
    return logger


class Example:
    """Lightweight record with attribute access and an optional input-key set."""

    def __init__(self, base: Optional[Dict[str, Any]] = None, **kwargs: Any):
        self._store: Dict[str, Any] = dict(base or {})
        self._store.update(kwargs)
        self._input_keys: Optional[set] = None

    def __getattr__(self, key: str) -> Any:
        if key.startswith("__") and key.endswith("__"):
            raise AttributeError
        try:
            return self._store[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        if key.startswith("_"):
            super().__setattr__(key, value)
        else:
            self._store[key] = value

    def __getitem__(self, key: str) -> Any:
        return self._store[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._store)

    def with_inputs(self, *keys: str) -> "Example":
        copied = Example(base=self._store)
        copied._input_keys = set(keys)
        return copied

    def inputs(self) -> "Example":
        if self._input_keys is None:
            raise ValueError("Inputs have not been set. Use `example.with_inputs(...)` first.")
        return Example(base={k: self._store.get(k) for k in self._input_keys})

    def labels(self) -> "Example":
        input_keys = set(self.inputs().to_dict().keys())
        return Example(base={k: v for k, v in self._store.items() if k not in input_keys})

    def __repr__(self) -> str:
        return f"Example({self._store})"


@dataclass
class Prediction:
    """Minimal prediction container for JSON-friendly dumps."""

    outputs: Dict[str, Any]


class BaseComponent:
    """Minimal component interface used by this repo's baselines."""

    def __init__(
        self,
        description: str,
        input_fields: Optional[Sequence[str]] = None,
        output_fields: Optional[Sequence[str]] = None,
        variable: Optional[Any] = None,
        variable_search_space: Optional[Dict[str, List[Any]]] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.description = description
        self.input_fields = list(input_fields or [])
        self.output_fields = list(output_fields or [])
        self.variable = variable
        self.variable_search_space = variable_search_space
        self.config = SimpleNamespace(**(config or {}))
        self.traj: Dict[str, Any] = {}

    def forward(self, **inputs: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def __call__(self, **inputs: Any) -> Dict[str, Any]:
        out = self.forward(**inputs)
        if not isinstance(out, dict):
            raise TypeError(f"{type(self).__name__}.forward() must return a dict, got {type(out)}")
        self.traj = {"input": dict(inputs), "output": dict(out), "variable": self.variable}
        return out


def _filter_kwargs(func: Callable, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(func)
    params = sig.parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _is_textgrad_variable(value: Any) -> bool:
    return all(
        hasattr(value, attr)
        for attr in ("value", "predecessors", "requires_grad")
    )


def _to_plain(value: Any) -> Any:
    if _is_textgrad_variable(value):
        return getattr(value, "value", value)
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_plain(v) for v in value)
    return value


def _collect_textgrad_predecessors(value: Any, seen: Dict[int, Any]) -> None:
    if _is_textgrad_variable(value):
        seen[id(value)] = value
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_textgrad_predecessors(item, seen)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_textgrad_predecessors(item, seen)


def create_textgrad_input_variable(
    *,
    inputs: Dict[str, Any],
    role_description: str = "input to the LLM",
    prompt_text: Optional[str] = None,
) -> Any:
    try:
        import textgrad as tg  # type: ignore
    except Exception as err:
        raise ImportError(
            "Missing dependency: textgrad. This package vendors it under `src/tep/vendor/textgrad` "
            "and the system modules add it to sys.path automatically."
        ) from err

    predecessors_by_id: Dict[int, Any] = {}
    _collect_textgrad_predecessors(inputs, predecessors_by_id)
    predecessors = list(predecessors_by_id.values())
    requires_grad = any(bool(getattr(v, "requires_grad", False)) for v in predecessors)
    rendered_prompt = str(prompt_text) if prompt_text is not None else format_input_fields(**inputs)
    prompt_var = tg.Variable(
        rendered_prompt,
        role_description=role_description,
        requires_grad=requires_grad,
        predecessors=predecessors,
    )
    if predecessors and requires_grad:
        try:
            from textgrad.autograd.function import BackwardContext  # type: ignore
            from textgrad.autograd.string_based_ops import StringBasedFunction  # type: ignore

            inputs_for_backward: Dict[str, Any] = {}
            for index, predecessor in enumerate(predecessors, start=1):
                role = getattr(predecessor, "get_role_description", lambda: None)()
                role_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(role or "module_input")).strip("_")
                key = f"{index}_{role_slug}" if role_slug else str(index)
                inputs_for_backward[key] = predecessor

            prompt_var.set_grad_fn(
                BackwardContext(
                    backward_fn=StringBasedFunction.backward_static,
                    response=prompt_var,
                    function_purpose=(
                        "Compose upstream module inputs/outputs into a single prompt for an LLM call."
                    ),
                    inputs=inputs_for_backward,
                )
            )
        except Exception:
            # Fallback: if TextGrad internals are unavailable, keep predecessor links.
            pass
    return prompt_var


class CompoundAISystem:
    """Sequential component runner + simple evaluation helper."""

    def __init__(
        self,
        *,
        components: Dict[str, BaseComponent],
        final_output_fields: Sequence[str],
        ground_fields: Sequence[str],
        eval_func: Callable,
        max_sample_workers: int = 4,
        max_eval_workers: int = 4,
        log_dir: Optional[str] = None,
        **_unused: Any,
    ):
        self.components = dict(components or {})
        self.execution_order = list(self.components.keys())
        self.final_output_fields = list(final_output_fields or [])
        self.ground_fields = list(ground_fields or [])
        self.eval_func = eval_func
        self.max_sample_workers = int(max_sample_workers)
        self.max_eval_workers = int(max_eval_workers)
        self.log_dir = log_dir
        if self.log_dir:
            Path(self.log_dir).mkdir(parents=True, exist_ok=True)

    def predict_one(self, example: Example) -> Prediction:
        context = example.to_dict() if isinstance(example, Example) else dict(example)

        for name in self.execution_order:
            component = self.components[name]
            comp_inputs = self._prepare_component_inputs(component, context)
            comp_outputs = component(**comp_inputs)
            context.update(comp_outputs)

        outputs = {k: _to_plain(context.get(k)) for k in self.final_output_fields}
        return Prediction(outputs=outputs)

    def evaluate_one(self, example: Example, *, return_pred: bool = False):
        context = example.to_dict() if isinstance(example, Example) else dict(example)

        for name in self.execution_order:
            component = self.components[name]
            comp_inputs = self._prepare_component_inputs(component, context)
            comp_outputs = component(**comp_inputs)
            context.update(comp_outputs)

        eval_kwargs = {
            k: _to_plain(context.get(k))
            for k in (self.final_output_fields + self.ground_fields)
        }
        score = self.eval_func(**_filter_kwargs(self.eval_func, eval_kwargs))

        if not return_pred:
            return score
        pred = Prediction(outputs={k: _to_plain(context.get(k)) for k in self.final_output_fields})
        return score, pred

    def evaluate_multiple(self, testset: Sequence[Example], *, return_pred: bool = False):
        # Keep implementation intentionally simple and deterministic.
        results = []
        for ex in testset:
            results.append(self.evaluate_one(ex, return_pred=return_pred))
        return results

    def _prepare_component_inputs(self, component: BaseComponent, context: Dict[str, Any]) -> Dict[str, Any]:
        raw_inputs = {k: context.get(k) for k in component.input_fields}
        if getattr(component, "accepts_textgrad_variables", False):
            return raw_inputs
        return {k: _to_plain(v) for k, v in raw_inputs.items()}


def eval_system(system: CompoundAISystem, testset: Sequence[Example], num_repeat: int = 1) -> Tuple[dict, list]:
    """Repeat evaluation `num_repeat` times and return summary metrics + last preds."""
    if num_repeat <= 0:
        raise ValueError("num_repeat must be >= 1")

    trial_means: List[float] = []
    last_preds: List[Prediction] = []
    for i in range(num_repeat):
        results = system.evaluate_multiple(testset, return_pred=True)
        scores: List[float] = []
        preds: List[Prediction] = []
        for item in results:
            if item is None:
                continue
            score, pred = item
            scores.append(float(score))
            preds.append(pred)

        mean_score = sum(scores) / len(scores) if scores else float("nan")
        trial_means.append(mean_score)
        last_preds = preds

    overall_mean = sum(trial_means) / len(trial_means)
    variance = (
        sum((x - overall_mean) ** 2 for x in trial_means) / len(trial_means)
        if len(trial_means) > 0
        else float("nan")
    )
    metrics = {f"trial_{i}": trial_means[i] for i in range(len(trial_means))}
    metrics.update({"mean": overall_mean, "std": variance ** 0.5})
    return metrics, last_preds


OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
_LLM_CALL_LOCK = Lock()
_LAST_LLM_CALL_TS = 0.0


def _is_retryable_llm_error(err: Exception) -> bool:
    """Best-effort check for transient LLM/API errors worth retrying."""
    name = type(err).__name__.lower()
    if any(
        token in name
        for token in (
            "ratelimit",
            "routerratelimit",
            "timeout",
            "serviceunavailable",
            "apiconnection",
        )
    ):
        return True

    status_code = getattr(err, "status_code", None)
    try:
        if status_code is not None and int(status_code) in {408, 409, 429, 500, 502, 503, 504}:
            return True
    except Exception:
        pass

    text = str(err).lower()
    return any(
        token in text
        for token in (
            "too many requests",
            "temporarily rate-limited",
            '"code":429',
            "retry_after_seconds",
            "connection reset",
            "service unavailable",
        )
    )


def _extract_retry_after_seconds(err: Exception) -> Optional[float]:
    """Extract provider-suggested retry delay when present."""
    for attr in ("retry_after_seconds", "retry_after"):
        val = getattr(err, attr, None)
        if val is not None:
            try:
                parsed = float(val)
                if parsed >= 0:
                    return parsed
            except Exception:
                pass

    response = getattr(err, "response", None)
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

    text = str(err)
    match = re.search(r"retry_after_seconds\"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text)
    if match:
        try:
            return float(match.group(1))
        except Exception:
            return None
    return None


def _retry_delay_seconds(
    err: Exception, attempt: int, base_seconds: float, max_seconds: float
) -> float:
    """Exponential backoff (with jitter), honoring provider retry hints."""
    hinted = _extract_retry_after_seconds(err)
    exp_backoff = min(max_seconds, max(0.0, base_seconds) * (2**max(0, attempt)))
    delay = max(exp_backoff, hinted or 0.0)
    jitter = random.uniform(0.0, min(1.0, max(0.0, base_seconds)))
    return min(max_seconds, delay + jitter)


def _apply_openrouter_defaults(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return kwargs

    kwargs.setdefault("api_key", api_key)
    api_base = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_BASE)
    kwargs.setdefault("api_base", api_base)

    # LiteLLM routes `anthropic/...` through Anthropic-native endpoints
    # (`/v1/messages`). When using OpenRouter's OpenAI-compatible endpoint,
    # force OpenRouter provider routing instead.
    model = kwargs.get("model")
    if (
        isinstance(model, str)
        and "openrouter.ai" in api_base
        and model.startswith("anthropic/")
    ):
        kwargs["model"] = f"openrouter/{model}"

    headers = {
        key: value
        for key, value in {
            "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER"),
            "X-Title": os.getenv("OPENROUTER_X_TITLE"),
        }.items()
        if value
    }
    if headers:
        existing = kwargs.get("additional_headers") or {}
        kwargs["additional_headers"] = {**headers, **existing}
    return kwargs


def _is_truthy_env(var_name: str, default: str = "0") -> bool:
    return str(os.getenv(var_name, default)).strip().lower() in {"1", "true", "yes", "on"}


def _configure_litellm_runtime(litellm_module: Any) -> None:
    """Apply local runtime defaults to reduce noise and improve stability."""
    # LiteLLM prints a "Give Feedback / Get Help" banner for each mapped exception.
    # Keep this suppressed by default for large eval runs; can be re-enabled if desired.
    if _is_truthy_env("TEP_LLM_SUPPRESS_LITELLM_BANNER", "1"):
        try:
            litellm_module.suppress_debug_info = True
        except Exception:
            pass


def _respect_min_request_interval(min_interval_seconds: float) -> None:
    """Optional global pacing between LLM calls to reduce provider throttling."""
    if min_interval_seconds <= 0:
        return
    global _LAST_LLM_CALL_TS
    with _LLM_CALL_LOCK:
        now = time.perf_counter()
        wait_seconds = min_interval_seconds - (now - _LAST_LLM_CALL_TS)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        _LAST_LLM_CALL_TS = time.perf_counter()


def get_llm_output(
    message: Any,
    model: str = "gpt-4o",
    max_new_tokens: int = 4096,
    temperature: float = 1.0,
    json_object: bool = False,
    system_prompt: Optional[str] = None,
    return_metrics: bool = False,
    **generation_kwargs: Any,
):
    """Call LiteLLM with OpenRouter env var defaults when present."""
    try:
        import litellm  # type: ignore
    except Exception as err:
        raise ImportError("Missing dependency: litellm. Install via `pip install litellm`.") from err
    _configure_litellm_runtime(litellm)

    if isinstance(message, str):
        messages = [{"role": "user", "content": message}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
    else:
        messages = message

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }

    # Local retry controls (removed from kwargs passed to LiteLLM).
    max_retries = int(generation_kwargs.pop("max_retries", os.getenv("TEP_LLM_MAX_RETRIES", 6)))
    retry_base_seconds = float(
        generation_kwargs.pop("retry_base_seconds", os.getenv("TEP_LLM_RETRY_BASE_SECONDS", 2))
    )
    retry_max_seconds = float(
        generation_kwargs.pop("retry_max_seconds", os.getenv("TEP_LLM_RETRY_MAX_SECONDS", 60))
    )
    min_interval_seconds = float(
        generation_kwargs.pop(
            "min_interval_seconds",
            os.getenv("TEP_LLM_MIN_INTERVAL_SECONDS", 0),
        )
    )

    kwargs.update(generation_kwargs)
    timeout_seconds = float(os.getenv("TEP_LLM_TIMEOUT_SECONDS", "0") or 0)
    if timeout_seconds > 0:
        kwargs["timeout"] = timeout_seconds
        kwargs["request_timeout"] = timeout_seconds
    kwargs = _apply_openrouter_defaults(kwargs)

    if json_object:
        kwargs["response_format"] = {"type": "json_object"}

    start = time.perf_counter()
    response = None
    for attempt in range(max_retries + 1):
        try:
            _respect_min_request_interval(min_interval_seconds)
            response = litellm.completion(**kwargs)
            break
        except Exception as err:
            if not _is_retryable_llm_error(err) or attempt >= max_retries:
                raise
            wait_seconds = _retry_delay_seconds(
                err,
                attempt=attempt,
                base_seconds=retry_base_seconds,
                max_seconds=retry_max_seconds,
            )
            logging.getLogger(__name__).warning(
                "Retryable LLM error (%s). Retrying in %.1fs (%d/%d).",
                type(err).__name__,
                wait_seconds,
                attempt + 1,
                max_retries,
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
    if response is None:
        raise RuntimeError("LLM call failed before receiving a response.")
    latency = time.perf_counter() - start

    content = response.choices[0].message.content
    if json_object:
        content = json.loads(content)

    if not return_metrics:
        return content

    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    metrics = {"model": kwargs.get("model", model), "latency": latency, "usage": usage}
    return content, metrics


def format_input_fields(**input_fields: Any) -> str:
    return "\n".join(f"{key}:\n{_to_plain(value)}" for key, value in input_fields.items())


def create_component_from_textgrad(
    blackboxllm: Any,
    input_fields: Sequence[str],
    output_fields: Sequence[str],
) -> BaseComponent:
    if len(output_fields) != 1:
        raise ValueError("TextGrad adapter supports exactly one output field.")

    class _TextGradComponent(BaseComponent):
        def __init__(self):
            prompt_var = getattr(blackboxllm, "system_prompt", None)
            super().__init__(
                description=f"TextGrad component wrapping {type(blackboxllm).__name__}.",
                input_fields=list(input_fields),
                output_fields=list(output_fields),
                variable=getattr(prompt_var, "value", prompt_var),
            )
            # Keep references for downstream prompt optimization workflows.
            self.blackboxllm = blackboxllm
            self.last_output_variable = None
            self.accepts_textgrad_variables = True

        def forward(self, **inputs: Any) -> Dict[str, Any]:
            input_var = create_textgrad_input_variable(inputs=inputs, role_description="input to the LLM")
            output_var = self.blackboxllm(input_var)
            self.last_output_variable = output_var
            prompt_var = getattr(self.blackboxllm, "system_prompt", None)
            self.variable = getattr(prompt_var, "value", prompt_var)
            return {output_fields[0]: output_var}

    return _TextGradComponent()
