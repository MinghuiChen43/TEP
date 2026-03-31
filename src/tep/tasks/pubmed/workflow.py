import os
import sys
from pathlib import Path
from typing import Callable, Dict, List

from tep import BaseComponent, CompoundAISystem, create_textgrad_input_variable

from tep.tasks.pubmed.eval import pubmed_eval_func

PUBMED_MODEL_CANDIDATES = [
    "openai/gpt-4o",
    "openai/gpt-3.5-turbo-0125",
    "openai/gpt-4-turbo",
    "anthropic/claude-3-5-haiku-20241022",
    "anthropic/claude-3-5-sonnet-20241022",
    "anthropic/claude-3-7-sonnet-20250219",
]
PUBMED_DEFAULT_MODEL = "openai/gpt-4o"


def _default_pubmed_model() -> str:
    env_override = os.getenv("PUBMED_DEFAULT_MODEL") or os.getenv("OPENROUTER_DEFAULT_MODEL")
    model = (env_override or PUBMED_DEFAULT_MODEL).strip()
    return model or PUBMED_DEFAULT_MODEL


def _pubmed_model_candidates(default_model: str) -> List[str]:
    env_value = (os.getenv("PUBMED_MODEL_CANDIDATES") or "").strip()
    if env_value:
        models = [m.strip() for m in env_value.split(",") if m.strip()]
        if models:
            return models
    return [default_model]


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
    return (model or "").strip()


class ModelSelectorModule(BaseComponent):
    """Discrete model-selection module (non-TextGrad)."""

    def __init__(
        self,
        *,
        task_name: str,
        input_fields: List[str],
        output_field: str,
        models_list: List[str],
        initial_model: str,
        fallback_model: str,
    ):
        super().__init__(
            description=f"Select model for {task_name}.",
            input_fields=input_fields,
            output_fields=[output_field],
            variable={"model_selection": _normalize_model_name(initial_model)},
            variable_search_space={"model_selection": list(models_list)},
        )
        self.output_field = output_field
        self.fallback_model = _normalize_model_name(fallback_model)

    def forward(self, **inputs):
        selected = _normalize_model_name(self.variable.get("model_selection"))
        if not selected:
            selected = self.fallback_model
        return {self.output_field: selected}


class RoutedTextGradLLMComponent(BaseComponent):
    """
    TextGrad component with a prompt variable and instance-level model routing.
    """

    def __init__(
        self,
        *,
        tg,
        description: str,
        input_fields: List[str],
        output_field: str,
        model_input_field: str,
        default_model: str,
        system_prompt: str,
        prompt_builder: Callable[[Dict[str, object]], str],
    ):
        self._tg = tg
        self.output_field = output_field
        self.model_input_field = model_input_field
        self.default_model = _normalize_model_name(default_model)
        self.prompt_builder = prompt_builder
        self._llm_by_model: Dict[str, object] = {}

        self.prompt_var = tg.Variable(
            system_prompt,
            requires_grad=True,
            role_description=f"system prompt for component `{output_field}`",
        )
        self.blackboxllm = self._get_or_create_llm(self.default_model)
        self.last_output_variable = None
        self.accepts_textgrad_variables = True

        super().__init__(
            description=description,
            input_fields=input_fields,
            output_fields=[output_field],
            variable=self.prompt_var.value,
        )

    def _get_or_create_llm(self, model_name: str):
        normalized = _normalize_model_name(model_name) or self.default_model
        llm = self._llm_by_model.get(normalized)
        if llm is None:
            engine = self._tg.get_engine(f"experimental:{normalized}", cache=False)
            llm = self._tg.BlackboxLLM(engine=engine, system_prompt=self.prompt_var)
            self._llm_by_model[normalized] = llm
        else:
            llm.system_prompt = self.prompt_var
            if getattr(llm, "llm_call", None) is not None:
                llm.llm_call.system_prompt = self.prompt_var
        return llm

    def forward(self, **inputs):
        selected_model = _normalize_model_name(inputs.get(self.model_input_field) or self.default_model)
        llm = self._get_or_create_llm(selected_model)

        prompt_text = self.prompt_builder(inputs)
        input_var = create_textgrad_input_variable(
            inputs=inputs,
            role_description=f"input to `{self.output_field}`",
            prompt_text=prompt_text,
        )
        response = llm(input_var)
        self.last_output_variable = response
        self.variable = self.prompt_var.value
        return {self.output_field: response}


def _context_prompt(inputs: Dict[str, object]) -> str:
    context = str(inputs.get("context") or "")
    question = str(inputs.get("question") or "")
    return (
        "Summarize key information from context needed to answer the medical question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Summary:"
    )


def _solver_prompt(inputs: Dict[str, object]) -> str:
    question = str(inputs.get("question") or "")
    summary = str(inputs.get("summary") or "")
    return (
        "Answer the medical question using the provided summary.\n"
        "Return only one word: yes, no, or maybe.\n\n"
        f"Question:\n{question}\n\n"
        f"Summary:\n{summary}\n\n"
        "Answer:"
    )


def build_workflow(*args, **kwargs):
    _ensure_textgrad_importable()
    _configure_litellm_for_openrouter()

    import textgrad as tg

    default_model = _normalize_model_name(_default_pubmed_model())
    model_candidates = [_normalize_model_name(m) for m in _pubmed_model_candidates(default_model)]

    context_model_selector = ModelSelectorModule(
        task_name="context analyst",
        input_fields=["context", "question"],
        output_field="context_analyst_model",
        models_list=model_candidates,
        initial_model=default_model,
        fallback_model=default_model,
    )
    context_analyst = RoutedTextGradLLMComponent(
        tg=tg,
        description="Context Analyst extracts key evidence from biomedical context.",
        input_fields=["context", "question", "context_analyst_model"],
        output_field="summary",
        model_input_field="context_analyst_model",
        default_model=default_model,
        system_prompt="You are a scientist summarizing biomedical evidence.",
        prompt_builder=_context_prompt,
    )
    solver_model_selector = ModelSelectorModule(
        task_name="problem solver",
        input_fields=["context", "question", "summary"],
        output_field="problem_solver_model",
        models_list=model_candidates,
        initial_model=default_model,
        fallback_model=default_model,
    )
    problem_solver = RoutedTextGradLLMComponent(
        tg=tg,
        description="Problem Solver predicts yes/no/maybe from summary.",
        input_fields=["question", "summary", "problem_solver_model"],
        output_field="answer",
        model_input_field="problem_solver_model",
        default_model=default_model,
        system_prompt="You are a scientist making final PubMedQA judgments.",
        prompt_builder=_solver_prompt,
    )

    system = CompoundAISystem(
        components={
            "context_model_selector": context_model_selector,
            "context_analyst": context_analyst,
            "solver_model_selector": solver_model_selector,
            "problem_solver": problem_solver,
        },
        final_output_fields=["answer"],
        ground_fields=["groundtruth"],
        eval_func=pubmed_eval_func,
        *args,
        **kwargs,
    )
    return system
