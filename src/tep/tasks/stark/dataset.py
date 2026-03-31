import ast
import json
import os
import os.path as osp
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from tep import Example


class STaRKDataset:
    """STaRK QA loader (CSV + official split indices).

    Prefers local files under `root/<name>/...` and only tries to download from
    HuggingFace if those files are missing.
    """

    def __init__(self, name: str, root: Optional[str] = None, human_generated_eval: bool = False):
        self.name = name
        self.root = root
        self.human_generated_eval = human_generated_eval
        self.dataset_root = osp.join(root, name) if root else None

        self._ensure_local_data()

        self.query_dir = osp.join(self.dataset_root, "stark_qa")
        filename = "stark_qa_human_generated_eval.csv" if human_generated_eval else "stark_qa.csv"
        self.qa_csv_path = osp.join(self.query_dir, filename)

        self.data = pd.read_csv(self.qa_csv_path)
        self.indices = sorted([int(x) for x in self.data["id"].tolist()])
        self._id_to_pos = {qid: pos for pos, qid in enumerate(self.indices)}

        self.split_dir = osp.join(self.dataset_root, "split")
        self.split_indices = self.get_idx_split()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        row = self.data[self.data["id"] == self.indices[idx]].iloc[0]
        raw = row["answer_ids"]
        answer_ids = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(answer_ids, (int, float)):
            answer_ids = [int(answer_ids)]
        answer_ids = [int(x) for x in (answer_ids or [])]
        return str(row["query"]), int(row["id"]), answer_ids, None

    def get_idx_split(self, test_ratio: float = 1.0) -> Dict[str, List[int]]:
        if self.human_generated_eval:
            return {"human_generated_eval": list(range(len(self.indices)))}

        split_idx: Dict[str, List[int]] = {}
        for split in ["train", "val", "test", "test-0.1"]:
            path = osp.join(self.split_dir, f"{split}.index")
            with open(path, "r", encoding="utf-8") as f:
                ids = [int(i) for i in f.read().split()]
            split_idx[split] = [self._id_to_pos[i] for i in ids if i in self._id_to_pos]

        if test_ratio < 1.0:
            split_idx["test"] = split_idx["test"][: int(len(split_idx["test"]) * test_ratio)]

        return split_idx

    def _ensure_local_data(self) -> None:
        if not self.dataset_root:
            raise ValueError("STaRKDataset requires `root` to be set.")

        qa_dir = osp.join(self.dataset_root, "stark_qa")
        split_dir = osp.join(self.dataset_root, "split")
        if osp.isdir(qa_dir) and osp.isdir(split_dir):
            return

        try:
            from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
        except Exception as err:
            raise FileNotFoundError(
                f"Missing STaRK data under `{self.dataset_root}`. "
                "Either add it to the repo or install `huggingface_hub` "
                "to allow auto-download."
            ) from err

        repo = "snap-stanford/stark"
        folder = f"qa/{self.name}"
        files = list_repo_files(repo, repo_type="dataset")
        folder_files = [f for f in files if f.startswith(folder + "/")]

        os.makedirs(self.dataset_root, exist_ok=True)
        for file in folder_files:
            cached_path = hf_hub_download(repo, file, repo_type="dataset")
            local_path = osp.join(self.dataset_root, osp.relpath(file, folder))
            os.makedirs(osp.dirname(local_path), exist_ok=True)
            if not osp.exists(local_path):
                Path(local_path).write_bytes(Path(cached_path).read_bytes())


def _safe_import_stark_loader():
    """Import stark_qa and surface friendlier errors for common ABI mismatches."""
    try:
        from stark_qa import load_skb  # type: ignore
    except AttributeError as err:
        if "_ARRAY_API" in str(err):
            raise RuntimeError(
                "stark_qa depends on RDKit builds compiled against NumPy < 2. "
                "Install a compatible stack, e.g. `pip install 'numpy<2' rdkit-pypi`."
            ) from err
        raise
    except ImportError as err:
        raise ImportError(
            "STARK-PRIME support requires `stark_qa`. Install it and its deps "
            "(RDKit + NumPy<2)."
        ) from err
    return load_skb


def _get_kb_size(kb) -> int:
    for attr in ("num_nodes", "n_nodes", "size"):
        val = getattr(kb, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    try:
        n = len(kb)
        if isinstance(n, int) and n > 0:
            return n
    except Exception:
        pass
    raise RuntimeError("Unable to determine KB size for sampling candidates.")


def _truncate(text: str, limit: int) -> str:
    text = text or ""
    return text[:limit] if len(text) > limit else text


def _filter_candidates_like_reference(
    candidates: List[int], answer_ids: List[int], rng: random.Random, n_candidates: int
) -> List[int]:
    """Match the reference selection policy: force one answer + top non-answers."""
    answer_ids = [int(x) for x in (answer_ids or [])]
    candidates = [int(x) for x in (candidates or [])]
    if n_candidates <= 0:
        return []

    answers_in_pool = [cid for cid in candidates if cid in answer_ids]
    if answers_in_pool:
        selected = rng.sample(answers_in_pool, 1)
    elif answer_ids:
        selected = [rng.choice(answer_ids)]
    elif candidates:
        selected = [rng.choice(candidates)]
    else:
        selected = []

    remaining = [cid for cid in candidates if cid not in selected]
    n_nonanswers = max(0, n_candidates - len(selected))
    non_selected = rng.sample(remaining, min(len(remaining), n_nonanswers)) if remaining else []
    while len(selected) + len(non_selected) < n_candidates and candidates:
        non_selected.append(rng.choice(candidates))

    out = selected + non_selected
    rng.shuffle(out)
    return out[:n_candidates]


def _resolve_vss_embedding_paths(root: str, emb_model: str, emb_dir: Optional[str]) -> Tuple[str, str]:
    base_emb_dir = emb_dir or osp.join(root, "emb")
    query_emb_dir = osp.join(base_emb_dir, "prime", emb_model, "query")
    node_emb_dir = osp.join(base_emb_dir, "prime", emb_model, "doc")
    query_emb_path = osp.join(query_emb_dir, "query_emb_dict.pt")
    node_emb_path = osp.join(node_emb_dir, "candidate_emb_dict.pt")
    if osp.exists(query_emb_path) and osp.exists(node_emb_path):
        return query_emb_dir, node_emb_dir
    raise FileNotFoundError(
        "STaRK VSS mode requires pretrained embedding files:\n"
        f"- {query_emb_path}\n"
        f"- {node_emb_path}\n"
        "Download embeddings first (see the original reference script "
        "`examples/systems/stark/functional/emb_download.py`)."
    )


def dataset_engine(
    root: str = "examples/data/stark",
    seed: int = 42,
    train_size: int = 250,
    val_size: int = 25,
    test_size: int = 100,
    n_candidates: int = 5,
    info_char_limit: int = 1024,
    candidate_mode: str = "random",
    emb_model: str = "text-embedding-ada-002",
    emb_dir: Optional[str] = None,
    vss_topk: int = 5,
    vss_device: str = "cpu",
    **kwargs,
) -> Tuple[List[Example], List[Example], List[Example]]:
    """Build STARK-PRIME examples without shipping large embedding artifacts.

    Modes:
    - random (default): sample candidates from the KB and set emb_scores to zero.
    - vss/paper: use STaRK VSS embeddings to retrieve candidates + emb_scores.
    """
    rng = random.Random(seed)
    candidate_mode = str(candidate_mode or "random").strip().lower()
    use_vss = candidate_mode in {"vss", "paper", "paper_faithful"}

    load_skb = _safe_import_stark_loader()
    kb = kwargs.get("kb") or load_skb("prime")
    kb_size = _get_kb_size(kb)
    n_candidates = max(1, int(n_candidates))

    qa_dataset = STaRKDataset("prime", root=root)
    idx_split = qa_dataset.get_idx_split()
    idx_split = {
        "train": [int(i) for i in idx_split.get("train", [])[: max(0, int(train_size))]],
        "val": [int(i) for i in idx_split.get("val", [])[: max(0, int(val_size))]],
        "test": [int(i) for i in idx_split.get("test", [])[: max(0, int(test_size))]],
    }

    def get_rel_info(node_id: int) -> str:
        try:
            name = getattr(kb[node_id], "name", "")
            node_type = getattr(kb[node_id], "type", "")
            rel = kb.get_rel_info(node_id)
            return _truncate(f"- name: {name}\n- type: {node_type}\n{rel}", info_char_limit)
        except Exception:
            return ""

    def get_text_info(node_id: int) -> str:
        try:
            return _truncate(kb.get_doc_info(node_id, add_rel=False, compact=False), info_char_limit)
        except Exception:
            return ""

    def sample_random_candidate_ids(answer_ids: List[int]) -> List[int]:
        answer_ids = [int(x) for x in (answer_ids or [])]
        if answer_ids:
            chosen_answer = rng.choice(answer_ids)
        else:
            chosen_answer = rng.randrange(kb_size)

        candidates = {chosen_answer}
        attempts = 0
        while len(candidates) < n_candidates and attempts < 10000:
            attempts += 1
            cid = rng.randrange(kb_size)
            if cid in candidates or cid in answer_ids:
                continue
            candidates.add(cid)

        candidate_list = list(candidates)
        rng.shuffle(candidate_list)
        return candidate_list

    if use_vss:
        try:
            import torch
            from stark_qa.models import VSS  # type: ignore
        except Exception as err:
            raise ImportError(
                "STaRK VSS mode requires `stark_qa` retrieval extras (including torch/faiss stack)."
            ) from err

        query_emb_dir, node_emb_dir = _resolve_vss_embedding_paths(
            root=root, emb_model=emb_model, emb_dir=emb_dir
        )
        vss = VSS(
            kb,
            query_emb_dir,
            node_emb_dir,
            emb_model=emb_model,
            device=vss_device,
        )
        candidate_ids_arr = list(getattr(vss, "candidate_ids"))
        candidate_id_to_pos = {int(cid): pos for pos, cid in enumerate(candidate_ids_arr)}
        vss_topk = max(int(vss_topk), n_candidates)

        def sample_vss_candidate_ids_and_scores(
            question: str, question_id: int, answer_ids: List[int]
        ) -> Tuple[List[int], List[float]]:
            query_emb = vss.get_query_emb(question, question_id, emb_model=emb_model)
            similarity = (
                torch.matmul(query_emb.to(vss.device).float(), vss.candidate_embs.T.float())
                .cpu()
                .view(-1)
            )
            k = min(vss_topk, int(similarity.shape[0]))
            top_values, top_positions = torch.topk(similarity, k=k)
            top_candidates = [int(candidate_ids_arr[p]) for p in top_positions.tolist()]
            top_score_map = {
                cid: float(score) for cid, score in zip(top_candidates, top_values.tolist())
            }

            filtered = _filter_candidates_like_reference(
                top_candidates, answer_ids, rng=rng, n_candidates=n_candidates
            )
            emb_scores: List[float] = []
            for cid in filtered:
                if cid in top_score_map:
                    emb_scores.append(round(top_score_map[cid], 2))
                    continue
                pos = candidate_id_to_pos.get(int(cid))
                if pos is None:
                    emb_scores.append(0.0)
                else:
                    emb_scores.append(round(float(similarity[pos].item()), 2))
            return filtered, emb_scores

    def build_examples(indices: List[int]) -> List[Example]:
        out: List[Example] = []
        for i in indices:
            question, question_id, answer_ids, _ = qa_dataset[i]
            if use_vss:
                candidate_ids, emb_scores = sample_vss_candidate_ids_and_scores(
                    question, question_id, answer_ids
                )
            else:
                candidate_ids = sample_random_candidate_ids(answer_ids)
                emb_scores = [0.0 for _ in range(n_candidates)]

            relation_list = [get_rel_info(cid) for cid in candidate_ids]
            text_list = [get_text_info(cid) for cid in candidate_ids]

            out.append(
                Example(
                    question=question,
                    question_id=question_id,
                    answer_ids=answer_ids,
                    candidate_ids=candidate_ids,
                    relation_info=json.dumps(relation_list, indent=2),
                    text_info=json.dumps(text_list, indent=2),
                    emb_scores=emb_scores,
                ).with_inputs("question", "relation_info", "text_info", "emb_scores")
            )
        return out

    return (
        build_examples(idx_split["train"]),
        build_examples(idx_split["val"]),
        build_examples(idx_split["test"]),
    )


if __name__ == "__main__":
    trainset, valset, testset = dataset_engine()
    print(f"Loaded {len(trainset)} train, {len(valset)} val, {len(testset)} test examples.")
    print(trainset[0])
