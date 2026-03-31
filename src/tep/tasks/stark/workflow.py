import os
import sys
from pathlib import Path

from tep import CompoundAISystem, create_component_from_textgrad

from tep.metrics.mrr import mrr
from tep.tasks.stark.common import FinalScorer

STARK_FIXED_MODEL = "anthropic/claude-3-haiku"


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


def _resolve_stark_model() -> str:
    model = (
        os.getenv("STARK_MODEL")
        or os.getenv("OPENROUTER_DEFAULT_MODEL")
        or STARK_FIXED_MODEL
    )
    return _normalize_model_name(model)


def build_workflow(*args, **kwargs):
    _ensure_textgrad_importable()
    _configure_litellm_for_openrouter()

    import textgrad as tg

    model = _resolve_stark_model()
    if (
        os.getenv("OPENROUTER_API_KEY")
        and model
        and not model.startswith("openrouter/")
        and (
            model.startswith("anthropic/")
            or model.startswith("openai/")
            or model.startswith("google/")
        )
    ):
        model = f"openrouter/{model}"
    engine = tg.get_engine(f"experimental:{model}", cache=False)

    relation_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You score 5 candidates for an entity-retrieval query using RELATIONAL information.\n"
            "If more or fewer candidates are provided, output valid JSON with keys \"1\"..\"N\" matching candidate order.\n"
            "Think step by step, but ONLY output valid JSON.\n"
            "Example: {\"1\": 0.1, \"2\": 0.0, \"3\": 0.7, \"4\": 0.2, \"5\": 0.0}"
        ),
    )
    text_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You score 5 candidates for an entity-retrieval query using TEXT/PROPERTY information.\n"
            "If more or fewer candidates are provided, output valid JSON with keys \"1\"..\"N\" matching candidate order.\n"
            "Think step by step, but ONLY output valid JSON.\n"
            "Example: {\"1\": 0.1, \"2\": 0.0, \"3\": 0.7, \"4\": 0.2, \"5\": 0.0}"
        ),
    )

    relation_scorer = create_component_from_textgrad(
        relation_llm, input_fields=["question", "relation_info"], output_fields=["relation_scores"]
    )
    text_scorer = create_component_from_textgrad(
        text_llm, input_fields=["question", "text_info"], output_fields=["text_scores"]
    )

    system = CompoundAISystem(
        components={
            "relation_scorer": relation_scorer,
            "text_scorer": text_scorer,
            "final_scorer": FinalScorer(),
        },
        final_output_fields=["final_scores"],
        ground_fields=["candidate_ids", "answer_ids"],
        eval_func=mrr,
        *args,
        **kwargs,
    )
    return system
