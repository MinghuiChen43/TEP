import os
import re
import sys
from pathlib import Path

from tep import BaseComponent, CompoundAISystem, create_textgrad_input_variable
from tep.metrics.pass_rate import pass_rate
from tep.tasks.bigcodebench.eval import Executor
from tep.tasks.bigcodebench.common import (
    default_openrouter_model,
    make_raw_chat_prompt,
    sanitize_code,
)

def _ensure_textgrad_importable():
    try:
        import textgrad as tg  # noqa: F401
    except ImportError:
        package_root = Path(__file__).resolve().parents[2]
        vendored = package_root / "vendor" / "textgrad"
        if vendored.exists():
            sys.path.insert(0, str(vendored))
        import textgrad as tg  # noqa: F401


def _configure_litellm_for_openrouter() -> None:
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_key:
        return

    api_base = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    try:
        import litellm
    except Exception:
        return
    litellm.api_key = openrouter_key
    litellm.api_base = api_base


def _normalize_model_name(model: str) -> str:
    model = (model or "").strip()
    return model


def _extract_code_block(text: str) -> str:
    match = re.search(r"```python\\s*(.*?)\\s*```", text or "", re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\\s*(.*?)\\s*```", text or "", re.DOTALL)
    if match:
        return match.group(1).strip()
    return (text or "").strip()


class TextGradCodeGenerator(BaseComponent):
    def __init__(self, blackboxllm, entry_point: str = "task_func"):
        super().__init__(
            description="Generate Python solution for coding problem (TextGrad).",
            input_fields=["question"],
            output_fields=["initial_code"],
            variable=(
                "Write a correct Python solution that follows the required `task_func` contract. "
                "Return ONLY one Python code block containing executable code."
            ),
        )
        self.blackboxllm = blackboxllm
        self.entry_point = entry_point
        self.last_output_variable = None
        self.accepts_textgrad_variables = True

    def forward(self, **inputs):
        prompt = make_raw_chat_prompt(
            inputs["question"], instruction_prefix=self.variable, split="complete"
        )
        input_var = create_textgrad_input_variable(
            inputs=inputs,
            role_description="coding prompt",
            prompt_text=prompt,
        )
        response = self.blackboxllm(input_var)
        self.last_output_variable = response
        code = sanitize_code(_extract_code_block(response.value), self.entry_point)
        response.set_value(code)
        return {"initial_code": response}


class TextGradUnitTestGenerator(BaseComponent):
    def __init__(self, blackboxllm):
        super().__init__(
            description="Generate additional unit tests (TextGrad).",
            input_fields=["question"],
            output_fields=["additional_unit_tests"],
            variable=(
                "Write focused Python `unittest` tests for the task, including normal and edge cases. "
                "Return ONLY one Python code block."
            ),
        )
        self.blackboxllm = blackboxllm
        self.last_output_variable = None
        self.accepts_textgrad_variables = True

    def forward(self, **inputs):
        prompt = f"{self.variable}\n\nTASK:\n{inputs['question']}\n\nUNIT TEST CODE:\n"
        input_var = create_textgrad_input_variable(
            inputs=inputs,
            role_description="unit test prompt",
            prompt_text=prompt,
        )
        response = self.blackboxllm(input_var)
        self.last_output_variable = response
        tests = _extract_code_block(response.value)
        if "unittest" not in tests and "TestCase" not in tests:
            tests = ""
        response.set_value(tests)
        return {"additional_unit_tests": response}


class TextGradFinalCodeGenerator(BaseComponent):
    def __init__(self, blackboxllm, entry_point: str = "task_func"):
        super().__init__(
            description="Refine code based on test results (TextGrad).",
            input_fields=["question", "initial_code", "additional_unit_tests", "execution_result"],
            output_fields=["code"],
            variable=(
                "Fix the Python solution so it passes tests while preserving required behavior and signature. "
                "Return ONLY one Python code block."
            ),
        )
        self.blackboxllm = blackboxllm
        self.entry_point = entry_point
        self.last_output_variable = None
        self.accepts_textgrad_variables = True

    def forward(self, **inputs):
        prompt = (
            f"{self.variable}\n\n"
            f"PROBLEM:\n{inputs['question']}\n\n"
            f"CURRENT CODE:\n```python\n{inputs['initial_code']}\n```\n\n"
            f"ADDITIONAL UNIT TESTS:\n```python\n{inputs['additional_unit_tests']}\n```\n\n"
            f"EXECUTION RESULT:\n{inputs['execution_result']}\n\n"
            f"FINAL CODE:\n"
        )
        input_var = create_textgrad_input_variable(
            inputs=inputs,
            role_description="repair prompt",
            prompt_text=prompt,
        )
        response = self.blackboxllm(input_var)
        self.last_output_variable = response
        code = sanitize_code(_extract_code_block(response.value), self.entry_point)
        response.set_value(code)
        return {"code": response}


def build_workflow(*args, **kwargs):
    _ensure_textgrad_importable()
    _configure_litellm_for_openrouter()

    import textgrad as tg

    model = _normalize_model_name(default_openrouter_model())
    if os.getenv("OPENROUTER_API_KEY") and model.startswith("anthropic/"):
        model = f"openrouter/{model}"
    engine = tg.get_engine(f"experimental:{model}", cache=False)

    code_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You are an expert Python coding assistant. "
            "Prioritize functional correctness for the exact requested function signature, "
            "handle edge cases, and avoid adding unrelated behavior."
        ),
    )
    tests_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You are an expert Python test engineer. "
            "Write deterministic unittest cases that catch correctness bugs and boundary failures."
        ),
    )
    repair_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You are an expert Python debugger. "
            "Patch code to satisfy failing tests with minimal, behavior-preserving changes."
        ),
    )

    system = CompoundAISystem(
        components={
            "code_generator": TextGradCodeGenerator(code_llm),
            "unit_test_generator": TextGradUnitTestGenerator(tests_llm),
            "executor": Executor(),
            "final_code_generator": TextGradFinalCodeGenerator(repair_llm),
        },
        final_output_fields=["code"],
        ground_fields=["unit_tests", "entry_point"],
        eval_func=pass_rate,
        *args,
        **kwargs,
    )
    return system
