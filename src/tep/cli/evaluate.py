import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml
from dotenv import load_dotenv

# Ensure package source root is importable.
SRC_DIR = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH = (
    PACKAGE_DIR / "tasks" / "bigcodebench" / "assets" / "split_seed42_500_25_70.json"
)

from tep.runtime.registry import registered_datasets, registered_workflows
from tep.runtime.prompt_state import (
    collect_trainable_components,
    describe_prompt_state_coverage,
    load_prompt_state_dict,
    restore_prompts,
)
from tep.runtime.split_utils import (
    apply_split_manifest,
    apply_train_subset_manifest,
    read_json,
)
from tep import eval_system, setup_logger


def _compute_retrieval_aux_metrics(dataset: Sequence[Any], preds: Sequence[Any]) -> Dict[str, Any]:
    """Compute top-1 and rank distribution for retrieval-style outputs when available."""
    n_total = 0
    n_scored = 0
    top1_hits = 0
    rank_counts: Dict[int, int] = {}
    mrr_sum = 0.0

    for ex, pred in zip(dataset, preds):
        n_total += 1
        outputs = getattr(pred, "outputs", None) if pred is not None else None
        if not isinstance(outputs, dict):
            continue
        final_scores = outputs.get("final_scores")
        candidate_ids = getattr(ex, "candidate_ids", None)
        answer_ids = getattr(ex, "answer_ids", None)
        if not final_scores or not candidate_ids or not answer_ids:
            continue
        if len(final_scores) != len(candidate_ids):
            continue

        n_scored += 1
        answers = set(answer_ids)
        ranked_idx = sorted(range(len(final_scores)), key=lambda i: final_scores[i], reverse=True)

        if candidate_ids[ranked_idx[0]] in answers:
            top1_hits += 1

        first_rank = None
        for rank, idx in enumerate(ranked_idx, start=1):
            if candidate_ids[idx] in answers:
                first_rank = rank
                break
        if first_rank is not None:
            rank_counts[first_rank] = rank_counts.get(first_rank, 0) + 1
            mrr_sum += 1.0 / first_rank

    if n_scored == 0:
        return {}

    return {
        "aux_top1_acc_last_trial": top1_hits / n_scored,
        "aux_mrr_last_trial_recomputed": mrr_sum / n_scored,
        "aux_rank_distribution_last_trial": {str(k): v for k, v in sorted(rank_counts.items())},
        "aux_scored_examples_last_trial": n_scored,
        "aux_total_examples": n_total,
    }


def _load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _apply_dataset_specific_defaults(args: Dict[str, Any]) -> Dict[str, Any]:
    if (
        args.get("dataset") == "bigcodebench"
        and not args.get("split_manifest")
        and BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH.exists()
    ):
        args["split_manifest"] = str(BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH)
    return args


def _parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a TEP workflow on a dataset.")
    parser.add_argument("config", nargs="?", help="YAML config path (optional)")

    parser.add_argument("--run_name", default="default")
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--workflow_name", default=None)
    parser.add_argument("--num_repeat", type=int, default=3)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--train_size", type=int, default=None)
    parser.add_argument("--val_size", type=int, default=None)
    parser.add_argument("--dev_size", type=int, default=None)
    parser.add_argument("--test_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--split_manifest", default=None)
    parser.add_argument("--train_subset_manifest", default=None)
    parser.add_argument("--train_subset_size", type=int, default=None)

    parser.add_argument("--output_dir", default="outputs/eval")
    parser.add_argument("--dotenv_path", default=".env")
    parser.add_argument("--max_sample_workers", type=int, default=4)
    parser.add_argument("--max_eval_workers", type=int, default=4)

    parser.add_argument("--system_state_dict_path", default=None)
    parser.add_argument("--initial_prompt_state", dest="system_state_dict_path")

    args = vars(parser.parse_args())

    config_path = args.get("config")
    if config_path and config_path.endswith(".yaml"):
        cfg = _load_yaml(config_path)
        for k, v in cfg.items():
            if k in args:
                if args[k] == parser.get_default(k):
                    args[k] = v
            else:
                args[k] = v

    for k, v in list(args.items()):
        if isinstance(v, str) and v.strip().lower() in {"none", "null"}:
            args[k] = None

    args = _apply_dataset_specific_defaults(args)
    return argparse.Namespace(**args)


def main():
    args = _parse_args()

    load_dotenv(args.dotenv_path)

    workflow_name = str(args.workflow_name or args.dataset)
    run_dir = osp.join(args.output_dir, args.dataset, workflow_name, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    logger = setup_logger(__name__, log_file=osp.join(run_dir, "output.log"))
    logger.info("Starting evaluation.")
    logger.info("Args: %s", json.dumps(vars(args), indent=2, sort_keys=True))
    if (
        args.dataset == "bigcodebench"
        and args.split_manifest == str(BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH)
    ):
        logger.info(
            "Using default BigCodeBench split manifest: %s",
            args.split_manifest,
        )

    workflow = registered_workflows[workflow_name](
        log_dir=run_dir,
        max_sample_workers=args.max_sample_workers,
        max_eval_workers=args.max_eval_workers,
    )
    if args.system_state_dict_path:
        loaded_prompt_values = load_prompt_state_dict(args.system_state_dict_path)
        trainable_components = collect_trainable_components(workflow)
        restore_prompts(trainable_components, loaded_prompt_values)
        coverage = describe_prompt_state_coverage(trainable_components, loaded_prompt_values)
        logger.info(
            "Loaded prompt state from %s | matched=%d | missing=%s | extra=%s",
            args.system_state_dict_path,
            len(coverage["matched"]),
            ",".join(coverage["missing"]) if coverage["missing"] else "(none)",
            ",".join(coverage["extra"]) if coverage["extra"] else "(none)",
        )

    split_manifest = read_json(args.split_manifest) if args.split_manifest else None
    dataset_kwargs = {k: v for k, v in vars(args).items() if v is not None}
    if split_manifest is not None:
        dataset_in_manifest = str(split_manifest.get("dataset") or "")
        if dataset_in_manifest and dataset_in_manifest != args.dataset:
            raise ValueError(
                f"split manifest dataset `{dataset_in_manifest}` does not match `--dataset {args.dataset}`."
            )
        manifest_kwargs = dict(split_manifest.get("dataset_kwargs") or {})
        if manifest_kwargs:
            dataset_kwargs = manifest_kwargs
            logger.info(
                "Using dataset kwargs from split manifest (%d keys).",
                len(dataset_kwargs),
            )

    trainset, valset, testset = registered_datasets[args.dataset](**dataset_kwargs)
    if split_manifest is not None:
        trainset, valset, testset, missing = apply_split_manifest(
            dataset=args.dataset,
            trainset=trainset,
            valset=valset,
            testset=testset,
            split_manifest=split_manifest,
        )
        logger.info(
            "Applied split manifest | train=%d val=%d test=%d | missing=%s",
            len(trainset),
            len(valset),
            len(testset),
            json.dumps(missing, sort_keys=True),
        )
        if any(missing.values()):
            raise ValueError(f"split manifest has missing example ids: {missing}")

    if args.train_subset_manifest:
        subset_manifest = read_json(args.train_subset_manifest)
        trainset, subset_stats = apply_train_subset_manifest(
            dataset=args.dataset,
            trainset=trainset,
            subset_manifest=subset_manifest,
            subset_size=args.train_subset_size,
        )
        logger.info(
            "Applied train subset manifest | requested=%d selected=%d missing=%d available=%d",
            subset_stats["requested"],
            subset_stats["selected"],
            subset_stats["missing"],
            subset_stats["available_train"],
        )
        if subset_stats["selected"] <= 0:
            raise ValueError(
                "train subset selection produced zero examples; check subset manifest/size."
            )

    dataset = valset if args.split == "val" else testset

    metrics, preds = eval_system(system=workflow, testset=dataset, num_repeat=args.num_repeat)
    metrics.update(_compute_retrieval_aux_metrics(dataset, preds))

    metrics_path = osp.join(run_dir, f"{args.split}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    preds_path = osp.join(run_dir, f"{args.split}_preds.json")
    try:
        with open(preds_path, "w", encoding="utf-8") as f:
            json.dump([getattr(p, "__dict__", None) for p in preds], f, indent=2)
    except Exception:
        pass

    logger.info("Metrics written to %s", metrics_path)
    logger.info("Final metrics: %s", json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
