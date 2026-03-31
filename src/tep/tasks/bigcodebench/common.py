import os


BIGCODEBENCH_FIXED_MODEL = "anthropic/claude-3-haiku"
BIGCODEBENCH_DEPENDENCY_MESSAGE = (
    "BigCodeBench support requires the external `bigcodebench` Python package. "
    "Install it before using the BigCodeBench workflow, evaluator, or pass-rate metric. "
    "Example: `pip install bigcodebench`."
)


def _normalized_model_name(raw: str) -> str:
    """Normalize env-provided model names (including accidental shell continuations)."""
    model = (raw or "").strip()
    if model.endswith("\\"):
        model = model[:-1].strip()
    return model


def default_openrouter_model() -> str:
    override = _normalized_model_name(
        os.getenv("BIGCODEBENCH_MODEL")
        or os.getenv("OPENROUTER_DEFAULT_MODEL")
        or ""
    )
    return override or BIGCODEBENCH_FIXED_MODEL


def make_raw_chat_prompt(task_prompt: str, split: str, instruction_prefix: str) -> str:
    assert instruction_prefix is not None, "instruction_prefix is required"
    if split == "complete":
        return f"{instruction_prefix}\n```\n{task_prompt.strip()}\n```\n"
    return f"{instruction_prefix}\n{task_prompt.strip()}\n"


def _raise_missing_bigcodebench(err: ModuleNotFoundError) -> None:
    raise ModuleNotFoundError(BIGCODEBENCH_DEPENDENCY_MESSAGE) from err


def sanitize_code(raw_code: str, entry_point: str) -> str:
    try:
        from bigcodebench.sanitize import sanitize
    except ModuleNotFoundError as err:
        _raise_missing_bigcodebench(err)
    return sanitize(raw_code, entry_point)


def run_untrusted_check(
    code: str,
    unit_tests: str,
    entry_point: str,
):
    try:
        from bigcodebench.eval import untrusted_check
    except ModuleNotFoundError as err:
        _raise_missing_bigcodebench(err)
    return untrusted_check(
        code,
        unit_tests,
        entry_point,
        max_as_limit=300 * 1024,
        max_data_limit=300 * 1024,
        max_stack_limit=300 * 1024,
        min_time_limit=2,
        gt_time_limit=5,
    )
