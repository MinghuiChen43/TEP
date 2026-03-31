import re

from tep import BaseComponent, CompoundAISystem, get_llm_output

PUBMED_FIXED_MODEL = "openai/gpt-4o"


def extract_answer_yesno(input_string: str) -> str:
    pattern = r"(?i)\b(yes|no|maybe)\b"
    match = re.search(pattern, input_string or "")
    return match.group(1).lower() if match else (input_string or "").strip().lower()


def pubmed_eval_func(answer: str, groundtruth: str) -> float:
    predicted = extract_answer_yesno(answer)
    gt = (groundtruth or "").strip().lower()
    return 1.0 if predicted == gt else 0.0


class PubMedAnswerer(BaseComponent):
    def __init__(self, model: str = None, max_tokens: int = 256, temperature: float = 0.0):
        super().__init__(
            description="Answer PubMedQA yes/no/maybe from question+context (CoT baseline; answer only).",
            input_fields=["question", "context"],
            output_fields=["answer"],
            variable=(
                "You are a scientist answering PubMedQA.\n"
                "Think step by step, but ONLY output one word: yes, no, or maybe."
            ),
            config={
                "model": model or PUBMED_FIXED_MODEL,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def forward(self, **inputs):
        question = inputs["question"]
        context = inputs["context"]
        prompt = (
            f"{self.variable}\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:"
        )
        answer = get_llm_output(
            message=prompt,
            model=self.config.model,
            max_new_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        return {"answer": (answer or "").strip()}


def build_workflow(*args, **kwargs):
    system = CompoundAISystem(
        components={"answerer": PubMedAnswerer()},
        final_output_fields=["answer"],
        ground_fields=["groundtruth"],
        eval_func=pubmed_eval_func,
        *args,
        **kwargs,
    )
    return system
