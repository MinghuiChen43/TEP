import json

from tep import BaseComponent


def _infer_candidate_count(inputs) -> int:
    for key in ("candidate_ids", "emb_scores"):
        value = inputs.get(key)
        if isinstance(value, (list, tuple)) and value:
            return len(value)

    for key in ("relation_scores", "text_scores"):
        raw = inputs.get(key)
        try:
            payload = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        if isinstance(payload, list) and payload:
            return len(payload)
        if isinstance(payload, dict):
            numeric_keys = []
            for item in payload:
                try:
                    numeric_keys.append(int(str(item).strip()))
                except Exception:
                    continue
            if numeric_keys:
                return max(numeric_keys)

    return 5


def _ordered_scores(raw_scores, expected_len: int):
    zeros = [0.0 for _ in range(expected_len)]
    if expected_len <= 0:
        return []
    if raw_scores is None:
        return zeros

    try:
        payload = json.loads(raw_scores) if isinstance(raw_scores, str) else raw_scores
    except Exception:
        return zeros

    if isinstance(payload, list):
        try:
            values = [float(x) for x in payload]
        except Exception:
            return zeros
        return values[:expected_len] + [0.0 for _ in range(max(0, expected_len - len(values)))]

    if isinstance(payload, dict):
        values = [0.0 for _ in range(expected_len)]
        any_valid = False
        for key, value in payload.items():
            try:
                idx = int(str(key).strip()) - 1
                score = float(value)
            except Exception:
                continue
            if 0 <= idx < expected_len:
                values[idx] = score
                any_valid = True
        return values if any_valid else zeros

    return zeros


class FinalScorer(BaseComponent):
    def __init__(self):
        super().__init__(
            description=(
                "Combine embedding, relation, and text scores into final scores for STARK candidates."
            ),
            input_fields=["question", "candidate_ids", "emb_scores", "relation_scores", "text_scores"],
            output_fields=["final_scores"],
            variable={
                "relation_weight": 0.1,
                "text_weight": 0.1,
            },
            variable_search_space={
                "relation_weight": [0.1, 1.0],
                "text_weight": [0.1, 1.0],
            },
        )

    def forward(self, **inputs):
        candidate_count = _infer_candidate_count(inputs)
        emb_scores = list(inputs.get("emb_scores") or [])
        emb_scores = emb_scores[:candidate_count] + [0.0 for _ in range(max(0, candidate_count - len(emb_scores)))]
        relation_scores = _ordered_scores(inputs.get("relation_scores"), candidate_count)
        text_scores = _ordered_scores(inputs.get("text_scores"), candidate_count)

        relation_weight = self.variable["relation_weight"]
        text_weight = self.variable["text_weight"]

        final_scores = [
            relation_weight * r + text_weight * t + e
            for r, t, e in zip(relation_scores, text_scores, emb_scores)
        ]
        return {"final_scores": [round(x, 2) for x in final_scores]}
