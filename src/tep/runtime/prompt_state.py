import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def ensure_textgrad_importable() -> Any:
    try:
        import textgrad as tg  # type: ignore
    except ImportError:
        package_root = Path(__file__).resolve().parents[1]
        vendored = package_root / "vendor" / "textgrad"
        if vendored.exists():
            sys.path.insert(0, str(vendored))
        import textgrad as tg  # type: ignore
    return tg


def load_prompt_state_dict(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Prompt state dict at `{path}` must be a JSON object.")
    return {str(key): str(value) for key, value in payload.items() if value is not None}


def collect_trainable_components(
    system: Any,
    *,
    tg: Optional[Any] = None,
) -> List[Tuple[str, Any, Any]]:
    tg_module = tg or ensure_textgrad_importable()
    trainable: List[Tuple[str, Any, Any]] = []

    for name in getattr(system, "execution_order", []):
        component = system.components[name]
        blackboxllm = getattr(component, "blackboxllm", None)
        if blackboxllm is None:
            continue

        prompt_var = getattr(blackboxllm, "system_prompt", None)
        if prompt_var is None:
            continue

        if not isinstance(prompt_var, tg_module.Variable):
            prompt_var = tg_module.Variable(
                str(prompt_var),
                requires_grad=True,
                role_description=f"system prompt for component `{name}`",
            )
            blackboxllm.system_prompt = prompt_var
            if getattr(blackboxllm, "llm_call", None) is not None:
                blackboxllm.llm_call.system_prompt = prompt_var

        prompt_var.requires_grad = True
        if not prompt_var.get_role_description():
            prompt_var.set_role_description(f"system prompt for component `{name}`")

        trainable.append((name, component, prompt_var))

    return trainable


def restore_prompts(
    trainable_components: Sequence[Tuple[str, Any, Any]],
    prompt_values: Dict[str, str],
) -> None:
    for name, _component, prompt_var in trainable_components:
        if name in prompt_values:
            prompt_var.set_value(prompt_values[name])


def describe_prompt_state_coverage(
    trainable_components: Sequence[Tuple[str, Any, Any]],
    prompt_values: Dict[str, str],
) -> Dict[str, List[str]]:
    trainable_names = {name for name, _, _ in trainable_components}
    return {
        "matched": sorted(name for name in prompt_values if name in trainable_names),
        "missing": sorted(name for name in trainable_names if name not in prompt_values),
        "extra": sorted(name for name in prompt_values if name not in trainable_names),
    }
