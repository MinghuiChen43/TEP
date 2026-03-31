import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

from tep import Example

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None


def _extract_context_documents(row) -> List[str]:
    context = row.get("context")
    docs: List[str] = []

    if isinstance(context, dict):
        titles = list(context.get("title") or [])
        sentences = list(context.get("sentences") or [])
        for title, sent_list in zip(titles, sentences):
            if isinstance(sent_list, list):
                sent_text = " ".join(str(x) for x in sent_list if x)
            else:
                sent_text = str(sent_list or "")
            entry = f"{title}: {sent_text}".strip(": ").strip()
            if entry:
                docs.append(entry)
        return docs

    if isinstance(context, list):
        # Some mirrors store context as [[title, [sentences...]], ...]
        for item in context:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                title = str(item[0] or "")
                sent_list = item[1]
                if isinstance(sent_list, list):
                    sent_text = " ".join(str(x) for x in sent_list if x)
                else:
                    sent_text = str(sent_list or "")
                entry = f"{title}: {sent_text}".strip(": ").strip()
                if entry:
                    docs.append(entry)
            elif item:
                docs.append(str(item))
        return docs

    if context:
        return [str(context)]

    return docs


def _to_examples(rows, *, include_context_documents: bool) -> List[Example]:
    out: List[Example] = []
    for row in rows:
        question = row.get("question", "")
        answer = row.get("answer", row.get("gd_answer", ""))
        if include_context_documents:
            out.append(
                Example(
                    question=question,
                    context_documents=_extract_context_documents(row),
                    gd_answer=answer,
                ).with_inputs("question", "context_documents")
            )
        else:
            out.append(
                Example(
                    question=question,
                    gd_answer=answer,
                ).with_inputs("question")
            )
    return out


def _load_hotpot_dataset(subset: str):
    try:
        return load_dataset("hotpot_qa", subset)
    except Exception as err:
        err_name = type(err).__name__.lower()
        err_text = str(err).lower()
        if "unexpectedsplits" not in err_name and "unexpectedsplits" not in err_text:
            raise
        # Some datasets versions produce extra generated split metadata; bypass split verification.
        return load_dataset("hotpot_qa", subset, verification_mode="no_checks")


def _load_joblib_rows(path: Path) -> List[Dict[str, Any]]:
    if joblib is None:
        raise RuntimeError("joblib is required to load HotpotQA joblib test files.")

    payload = joblib.load(str(path))
    if hasattr(payload, "reset_index"):
        payload = payload.reset_index(drop=True)
    if hasattr(payload, "to_dict"):
        try:
            return list(payload.to_dict(orient="records"))
        except Exception:
            pass
    if isinstance(payload, list):
        return list(payload)
    raise TypeError(f"Unsupported joblib payload type: {type(payload)}")


def dataset_engine(
    train_size: int = 1000,
    dev_size: int = 250,
    test_size: int = 100,
    seed: int = 1,
    subset: str = "distractor",
    use_context_documents: bool = True,
    test_path: Optional[str] = None,
    **kwargs,
) -> Tuple[List[Example], List[Example], List[Example]]:
    """
    Load HotpotQA using HuggingFace `datasets` (no DSPy dependency).

    Note: HotpotQA on HF does not provide answers for the public "test" split.
    By default we derive both val/test from the "validation" split by slicing.
    If `test_path` points to a joblib file (reference-style distractor sample),
    we use that file for test examples.

    Defaults:
      - train_size = 1000
      - dev_size = 250
      - test_size = 100
    """
    ds = _load_hotpot_dataset(subset)

    train_rows = list(ds["train"])
    validation_rows = list(ds["validation"])

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)

    train_rows = train_rows[: max(0, int(train_size))]
    dev_size_int = max(0, int(dev_size))
    test_size_int = max(0, int(test_size))
    val_rows = validation_rows[:dev_size_int]
    test_rows: List[Dict[str, Any]]

    resolved_test_path = Path(str(test_path)).expanduser() if test_path else None
    if resolved_test_path and resolved_test_path.exists():
        loaded_rows = _load_joblib_rows(resolved_test_path)
        rng.shuffle(loaded_rows)
        test_rows = loaded_rows[:test_size_int]
    else:
        test_rows = validation_rows[dev_size_int : dev_size_int + test_size_int]

    trainset = _to_examples(
        train_rows, include_context_documents=bool(use_context_documents)
    )
    valset = _to_examples(
        val_rows, include_context_documents=bool(use_context_documents)
    )
    testset = _to_examples(
        test_rows, include_context_documents=bool(use_context_documents)
    )

    return trainset, valset, testset


if __name__ == "__main__":
    trainset, valset, testset = dataset_engine(train_size=5, dev_size=2, test_size=2)
    print(
        f"Loaded {len(trainset)} train, {len(valset)} val, {len(testset)} test examples."
    )
    print(trainset[0])
