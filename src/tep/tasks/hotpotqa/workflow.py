import os
import re
import sys
from pathlib import Path
from typing import Iterable, List

from tep import BaseComponent, CompoundAISystem, create_component_from_textgrad

from tep.metrics.f1 import f1_score

HOTPOTQA_FIXED_MODEL = "openrouter/openrouter/free"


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
    # Keep OpenRouter model IDs intact. Stripping a prefix here can turn
    # `openrouter/openrouter/free` into `openrouter/free` (invalid model id).
    if model == "openrouter/free":
        return "openrouter/openrouter/free"
    return model


def _resolve_hotpot_model() -> str:
    model = (
        os.getenv("HOTPOTQA_MODEL")
        or os.getenv("OPENROUTER_DEFAULT_MODEL")
        or HOTPOTQA_FIXED_MODEL
    )
    return _normalize_model_name(model)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class KeywordRetriever(BaseComponent):
    """Simple lexical retriever with tunable top-k."""

    def __init__(self, k: int = 1):
        super().__init__(
            description="Retrieve relevant passages from provided Hotpot context documents.",
            input_fields=["search_keywords", "context_documents"],
            output_fields=["retrieve_content"],
            variable={"k": int(k)},
            variable_search_space={"k": [1, 5, 10, 25]},
        )

    def _doc_score(self, keywords: Iterable[str], doc: str) -> int:
        keyword_set = set(keywords)
        if not keyword_set:
            return 0
        doc_tokens = set(_tokenize(doc))
        return len(keyword_set.intersection(doc_tokens))

    def forward(self, **inputs):
        search_keywords = str(inputs.get("search_keywords") or "")
        docs_raw = inputs.get("context_documents")

        if isinstance(docs_raw, (list, tuple)):
            docs = [str(d) for d in docs_raw if d]
        elif docs_raw:
            docs = [str(docs_raw)]
        else:
            docs = []

        if not docs:
            return {"retrieve_content": ""}

        k = max(1, int(self.variable.get("k", 1)))
        keywords = _tokenize(search_keywords)

        if keywords:
            ranked = sorted(
                enumerate(docs),
                key=lambda item: (-self._doc_score(keywords, item[1]), item[0]),
            )
        else:
            ranked = list(enumerate(docs))

        selected = [doc for _idx, doc in ranked[: min(k, len(ranked))]]
        retrieve_content = "\n\n".join(f"[{i+1}] {doc}" for i, doc in enumerate(selected))
        return {"retrieve_content": retrieve_content}


def build_workflow(*args, **kwargs):
    _ensure_textgrad_importable()
    _configure_litellm_for_openrouter()

    import textgrad as tg

    model = _resolve_hotpot_model()
    engine = tg.get_engine(f"experimental:{model}", cache=False)

    question_rewriter_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "Rewrite the question to be explicit and retrieval-friendly.\n"
            "Return only the rewritten question."
        ),
    )
    info_extractor_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "Extract concise search keywords for retrieval from the rewritten question.\n"
            "Return only the keywords as a short comma-separated list."
        ),
    )
    hint_generator_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "Given a rewritten question and retrieved passages, produce concise evidence hints.\n"
            "Return only the hints."
        ),
    )
    answer_generator_llm = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "Given the rewritten question and hints, answer with a short final answer.\n"
            "Do not include reasoning."
        ),
    )

    question_rewriter = create_component_from_textgrad(
        question_rewriter_llm,
        input_fields=["question"],
        output_fields=["rewritten_query"],
    )
    info_extractor = create_component_from_textgrad(
        info_extractor_llm,
        input_fields=["rewritten_query"],
        output_fields=["search_keywords"],
    )
    retriever = KeywordRetriever(k=1)
    hint_generator = create_component_from_textgrad(
        hint_generator_llm,
        input_fields=["rewritten_query", "retrieve_content"],
        output_fields=["hints"],
    )
    answer_generator = create_component_from_textgrad(
        answer_generator_llm,
        input_fields=["rewritten_query", "hints"],
        output_fields=["answer"],
    )

    system = CompoundAISystem(
        components={
            "question_rewriter": question_rewriter,
            "info_extractor": info_extractor,
            "retriever": retriever,
            "hint_generator": hint_generator,
            "answer_generator": answer_generator,
        },
        final_output_fields=["answer"],
        ground_fields=["gd_answer"],
        eval_func=f1_score,
        *args,
        **kwargs,
    )
    return system
