import datetime as _dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def utc_timestamp() -> str:
    return _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, payload: Dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _to_dict(example: Any) -> Dict[str, Any]:
    if hasattr(example, "to_dict"):
        return example.to_dict()
    if isinstance(example, dict):
        return dict(example)
    return dict(getattr(example, "__dict__", {}))


def _stable_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _base_example_id(dataset: str, example: Any) -> str:
    dataset = (dataset or "").strip().lower()
    ex = _to_dict(example)

    if dataset == "bigcodebench":
        task_id = str(ex.get("task_id") or "").strip()
        if task_id:
            return f"bigcodebench:{task_id}"
        return f"bigcodebench:{_stable_hash(ex)}"

    if dataset == "stark":
        qid = ex.get("question_id")
        if qid is not None:
            return f"stark:{qid}"
        return f"stark:{_stable_hash({'question': ex.get('question'), 'answer_ids': ex.get('answer_ids')})}"

    if dataset == "hotpotqa":
        payload = {
            "question": ex.get("question"),
            "gd_answer": ex.get("gd_answer"),
            "context_documents": ex.get("context_documents"),
        }
        return f"hotpotqa:{_stable_hash(payload)}"

    if dataset == "pubmed":
        payload = {
            "question": ex.get("question"),
            "context": ex.get("context"),
            "groundtruth": ex.get("groundtruth"),
        }
        return f"pubmed:{_stable_hash(payload)}"

    return f"{dataset}:{_stable_hash(ex)}"


def split_ids_for_examples(
    dataset: str,
    trainset: Sequence[Any],
    valset: Sequence[Any],
    testset: Sequence[Any],
) -> Dict[str, List[str]]:
    """
    Build stable ids for train/val/test in order.

    When duplicate examples produce the same base id, append a deterministic
    occurrence suffix (#1, #2, ...) based on first-seen order across all splits.
    """
    seen_count: Dict[str, int] = {}
    ids = {"train": [], "val": [], "test": []}

    def _assign(split: str, rows: Sequence[Any]) -> None:
        for row in rows:
            base = _base_example_id(dataset, row)
            n = seen_count.get(base, 0)
            seen_count[base] = n + 1
            eid = base if n == 0 else f"{base}#{n}"
            ids[split].append(eid)

    _assign("train", trainset)
    _assign("val", valset)
    _assign("test", testset)
    return ids


def apply_split_manifest(
    *,
    dataset: str,
    trainset: Sequence[Any],
    valset: Sequence[Any],
    testset: Sequence[Any],
    split_manifest: Dict[str, Any],
) -> Tuple[List[Any], List[Any], List[Any], Dict[str, int]]:
    ids_current = split_ids_for_examples(dataset, trainset, valset, testset)
    id_to_example: Dict[str, Any] = {}
    for split_name, rows in (("train", trainset), ("val", valset), ("test", testset)):
        for eid, row in zip(ids_current[split_name], rows):
            id_to_example[eid] = row

    missing = {"train": 0, "val": 0, "test": 0}

    def _materialize(key: str) -> List[Any]:
        out: List[Any] = []
        want_ids = list(split_manifest.get(f"{key}_ids") or [])
        for eid in want_ids:
            row = id_to_example.get(eid)
            if row is None:
                missing[key] += 1
                continue
            out.append(row)
        return out

    train_out = _materialize("train")
    val_out = _materialize("val")
    test_out = _materialize("test")
    return train_out, val_out, test_out, missing


def apply_train_subset_manifest(
    *,
    dataset: str,
    trainset: Sequence[Any],
    subset_manifest: Dict[str, Any],
    subset_size: Optional[int] = None,
) -> Tuple[List[Any], Dict[str, int]]:
    ids_current = split_ids_for_examples(dataset, trainset, (), ())
    train_id_to_example = {eid: row for eid, row in zip(ids_current["train"], trainset)}

    ranked_ids = list(subset_manifest.get("train_ranked_ids") or [])
    if not ranked_ids:
        ranked_ids = list(subset_manifest.get("train_ids") or [])
    if not ranked_ids:
        raise ValueError("subset manifest must contain `train_ranked_ids` or `train_ids`.")

    n = len(ranked_ids) if subset_size is None else max(0, int(subset_size))
    selected_ids = ranked_ids[:n]

    out: List[Any] = []
    missing = 0
    for eid in selected_ids:
        row = train_id_to_example.get(eid)
        if row is None:
            missing += 1
            continue
        out.append(row)

    stats = {
        "requested": len(selected_ids),
        "selected": len(out),
        "missing": missing,
        "available_train": len(trainset),
    }
    return out, stats


def parse_k_grid(text: str) -> List[int]:
    out: List[int] = []
    for chunk in str(text or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        out.append(int(chunk))
    dedup = sorted(set(k for k in out if k > 0))
    if not dedup:
        raise ValueError("k grid is empty after parsing; provide values like `8,16,32`.")
    return dedup


def _example_text(dataset: str, example: Any) -> str:
    ex = _to_dict(example)
    dataset = (dataset or "").strip().lower()

    if dataset == "hotpotqa":
        docs = ex.get("context_documents") or []
        if isinstance(docs, list):
            docs_text = "\n".join(str(x) for x in docs[:20])
        else:
            docs_text = str(docs)
        return f"question: {ex.get('question', '')}\ncontext: {docs_text}"

    if dataset == "pubmed":
        return f"question: {ex.get('question', '')}\ncontext: {ex.get('context', '')}"

    if dataset == "stark":
        return (
            f"question: {ex.get('question', '')}\n"
            f"relation_info: {str(ex.get('relation_info', ''))[:2000]}\n"
            f"text_info: {str(ex.get('text_info', ''))[:2000]}"
        )

    if dataset == "bigcodebench":
        # Keep this concise to avoid huge vectors dominated by unit tests.
        return f"task_id: {ex.get('task_id', '')}\nquestion: {ex.get('question', '')}"

    return json.dumps(ex, ensure_ascii=False, default=str)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _label_for_example(example: Any) -> Optional[str]:
    ex = _to_dict(example)
    for key in ("groundtruth", "gd_answer", "label"):
        val = ex.get(key)
        if val is None:
            continue
        text = str(val).strip().lower()
        if text:
            return text
    return None


def _compute_feature_matrix(texts: Sequence[str], dim: int) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    df = np.zeros(dim, dtype=np.float32)
    tf_rows: List[Dict[int, float]] = []

    for text in texts:
        tokens = _tokenize(text)
        if not tokens:
            tf_rows.append({})
            continue

        counts: Dict[int, float] = {}
        seen = set()
        for tok in tokens[:2048]:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % dim
            counts[idx] = counts.get(idx, 0.0) + 1.0
            seen.add(idx)
        for idx in seen:
            df[idx] += 1.0
        tf_rows.append(counts)

    idf = np.log((1.0 + float(n)) / (1.0 + df)) + 1.0
    mat = np.zeros((n, dim), dtype=np.float32)
    for row_idx, counts in enumerate(tf_rows):
        if not counts:
            continue
        norm = 0.0
        for idx, tf in counts.items():
            val = tf * float(idf[idx])
            mat[row_idx, idx] = val
            norm += val * val
        if norm > 0.0:
            mat[row_idx, :] /= math.sqrt(norm)
    return mat


def _seed_indices_by_label(features: np.ndarray, labels: Sequence[Optional[str]]) -> List[int]:
    groups: Dict[str, List[int]] = {}
    for idx, label in enumerate(labels):
        if label is None:
            continue
        groups.setdefault(label, []).append(idx)

    # Only use label seeding when labels are reasonably coarse.
    if len(groups) < 2 or len(groups) > 20:
        return []

    seeds: List[int] = []
    for label in sorted(groups):
        idxs = groups[label]
        if not idxs:
            continue
        vecs = features[idxs]
        centroid = vecs.mean(axis=0)
        denom = float(np.linalg.norm(centroid))
        if denom > 0.0:
            sims = vecs @ (centroid / denom)
        else:
            sims = np.zeros(len(idxs), dtype=np.float32)
        best_local = int(np.argmax(sims))
        seeds.append(idxs[best_local])
    return seeds


def representative_ranking(
    *,
    dataset: str,
    examples: Sequence[Any],
    seed: int = 42,
    feature_dim: int = 2048,
) -> List[int]:
    n = len(examples)
    if n <= 1:
        return list(range(n))

    texts = [_example_text(dataset, ex) for ex in examples]
    features = _compute_feature_matrix(texts, dim=feature_dim)

    norms = np.linalg.norm(features, axis=1)
    if float(np.max(norms)) == 0.0:
        rng = np.random.default_rng(seed)
        order = np.arange(n)
        rng.shuffle(order)
        return [int(i) for i in order.tolist()]

    labels = [_label_for_example(ex) for ex in examples]
    seed_indices = _seed_indices_by_label(features, labels)

    selected: List[int] = []
    chosen = np.zeros(n, dtype=bool)

    if not seed_indices:
        centroid = features.mean(axis=0)
        denom = float(np.linalg.norm(centroid))
        if denom > 0.0:
            sims = features @ (centroid / denom)
        else:
            sims = np.zeros(n, dtype=np.float32)
        first = int(np.argmax(sims))
        seed_indices = [first]

    for idx in seed_indices:
        if not chosen[idx]:
            selected.append(int(idx))
            chosen[idx] = True

    max_sim = np.full(n, -1.0, dtype=np.float32)
    for idx in selected:
        sim = features @ features[idx]
        max_sim = np.maximum(max_sim, sim)

    while len(selected) < n:
        max_sim[chosen] = np.inf
        next_idx = int(np.argmin(max_sim))
        if not np.isfinite(max_sim[next_idx]):
            break
        selected.append(next_idx)
        chosen[next_idx] = True
        sim = features @ features[next_idx]
        max_sim = np.maximum(max_sim, sim)

    if len(selected) < n:
        for idx in range(n):
            if not chosen[idx]:
                selected.append(idx)

    return selected


def make_subset_payload(
    *,
    dataset: str,
    split_manifest_path: str,
    ranked_train_ids: Sequence[str],
    k_grid: Sequence[int],
    method: str,
    seed: int,
    feature_dim: int,
) -> Dict[str, Any]:
    out = {
        "created_at": utc_timestamp(),
        "dataset": dataset,
        "split_manifest_path": str(split_manifest_path),
        "method": method,
        "seed": int(seed),
        "feature_dim": int(feature_dim),
        "k_grid": [int(k) for k in k_grid],
        "train_ranked_ids": list(ranked_train_ids),
        "k_subsets": {},
    }
    for k in k_grid:
        out["k_subsets"][str(int(k))] = list(ranked_train_ids[: int(k)])
    return out
