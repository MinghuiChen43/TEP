import re

from tep import BaseComponent, CompoundAISystem, get_llm_output

from tep.metrics.pass_rate import pass_rate
from tep.tasks.bigcodebench.common import default_openrouter_model, make_raw_chat_prompt, sanitize_code


def _extract_code_block(text: str) -> str:
    match = re.search(r"```python\\s*(.*?)\\s*```", text or "", re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\\s*(.*?)\\s*```", text or "", re.DOTALL)
    if match:
        return match.group(1).strip()
    return (text or "").strip()


class CodeGenerator(BaseComponent):
    """Generate a runnable Python solution for a given coding problem."""

    def __init__(self, model: str = None, max_tokens: int = 1572, temperature: float = 0.6):
        super().__init__(
            description="Generate Python solution for coding problem (CoT baseline; code only).",
            input_fields=["question"],
            output_fields=["initial_code"],
            variable=(
                "Write a correct, runnable Python solution.\n"
                "Think step by step, but ONLY output a python code block for the full solution."
            ),
            config={
                "model": model or default_openrouter_model(),
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def forward(self, **inputs):
        prompt = make_raw_chat_prompt(
            inputs["question"], instruction_prefix=self.variable, split="complete"
        )
        initial_code = get_llm_output(
            message=prompt,
            model=self.config.model,
            max_new_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        initial_code = sanitize_code(_extract_code_block(initial_code), "task_func")
        return {"initial_code": initial_code}


class UnitTestGenerator(BaseComponent):
    """Generate a set of Python unit tests to validate the correctness of the generated code."""

    def __init__(self, model: str = None, max_tokens: int = 1572, temperature: float = 0.6):
        super().__init__(
            description="Generate additional unit tests (CoT baseline; code only).",
            variable=(
                "Write Python `unittest` tests for the task.\n"
                "Think step by step, but ONLY output a python code block."
            ),
            input_fields=["question"],
            output_fields=["additional_unit_tests"],
            config={
                "model": model or default_openrouter_model(),
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def forward(self, **inputs):
        prompt = f"{self.variable}\n\nTASK:\n{inputs['question']}\n\nUNIT TEST CODE:\n"
        unit_tests = get_llm_output(
            message=prompt,
            model=self.config.model,
            max_new_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        unit_tests = _extract_code_block(unit_tests)
        return {"additional_unit_tests": unit_tests}


class Executor(BaseComponent):
    """Execute the generated code against the generated unit tests and return the results."""

    def __init__(self):
        super().__init__(
            description="Execute the generated Python code using the provided unit tests.",
            input_fields=["initial_code", "additional_unit_tests"],
            output_fields=["execution_result"],
        )

    def forward(self, initial_code, additional_unit_tests):
        result = pass_rate(initial_code, additional_unit_tests, entry_point="task_func")
        return {"execution_result": result}


class FinalCodeGenerator(BaseComponent):
    """Refine code based on test results."""

    def __init__(self, model: str = None, max_tokens: int = 1572, temperature: float = 0.6):
        super().__init__(
            description="Fix code based on test results (CoT baseline; code only).",
            input_fields=["question", "initial_code", "additional_unit_tests", "execution_result"],
            output_fields=["code"],
            variable=(
                "Fix the Python solution so it passes the tests.\n"
                "Think step by step, but ONLY output a python code block for the full solution."
            ),
            config={
                "model": model or default_openrouter_model(),
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def forward(self, **inputs):
        prompt = (
            f"{self.variable}\n\n"
            f"PROBLEM:\n{inputs['question']}\n\n"
            f"CURRENT CODE:\n```python\n{inputs['initial_code']}\n```\n\n"
            f"ADDITIONAL UNIT TESTS:\n```python\n{inputs['additional_unit_tests']}\n```\n\n"
            f"EXECUTION RESULT:\n{inputs['execution_result']}\n\n"
            f"FINAL CODE:\n"
        )
        code = get_llm_output(
            message=prompt,
            model=self.config.model,
            max_new_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        code = sanitize_code(_extract_code_block(code), "task_func")
        return {"code": code}


def build_workflow(*args, **kwargs):
    system = CompoundAISystem(
        components={
            "code_generator": CodeGenerator(),
            "unit_test_generator": UnitTestGenerator(),
            "executor": Executor(),
            "final_code_generator": FinalCodeGenerator(),
        },
        final_output_fields=["code"],
        ground_fields=["unit_tests", "entry_point"],
        eval_func=pass_rate,
        *args,
        **kwargs,
    )
    return system
