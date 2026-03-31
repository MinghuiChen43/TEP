import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        return False

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tep.runtime.registry import registered_datasets
from tep.runtime.split_utils import split_ids_for_examples, utc_timestamp, write_json


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and save a fixed train/val/test split manifest."
    )
    parser.add_argument("config", nargs="?", help="YAML config path (optional)")

    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--train_size", type=int, default=None)
    parser.add_argument("--val_size", type=int, default=None)
    parser.add_argument("--dev_size", type=int, default=None)
    parser.add_argument("--test_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--dataset_split_mode", default=None)
    parser.add_argument("--base_train_pool_size", type=int, default=None)

    parser.add_argument("--data_path", default=None)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--test_file", default=None)

    parser.add_argument("--root", default=None)
    parser.add_argument("--candidate_mode", default=None)
    parser.add_argument("--emb_model", default=None)
    parser.add_argument("--emb_dir", default=None)
    parser.add_argument("--vss_topk", type=int, default=None)
    parser.add_argument("--vss_device", default=None)
    parser.add_argument("--n_candidates", type=int, default=None)
    parser.add_argument("--info_char_limit", type=int, default=None)

    parser.add_argument("--dotenv_path", default=".env")
    parser.add_argument("--output", required=True, help="Output JSON manifest path.")
    parser.add_argument("--force", action="store_true", help="Overwrite output file if it exists.")

    args = vars(parser.parse_args())
    config_path = args.get("config")
    if config_path and config_path.endswith(".yaml"):
        cfg = _load_yaml(config_path)
        for k, v in cfg.items():
            if k in args and args[k] == parser.get_default(k):
                args[k] = v
            elif k not in args:
                args[k] = v

    for k, v in list(args.items()):
        if isinstance(v, str) and v.strip().lower() in {"none", "null"}:
            args[k] = None
    return argparse.Namespace(**args)


def main() -> None:
    args = _parse_args()
    load_dotenv(args.dotenv_path)

    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        raise FileExistsError(f"{out_path} exists. Use --force to overwrite.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_kwargs = {k: v for k, v in vars(args).items() if v is not None}
    for drop_key in ("output", "force", "dotenv_path", "config"):
        dataset_kwargs.pop(drop_key, None)

    dataset_name = str(args.dataset)
    if dataset_name not in registered_datasets:
        raise KeyError(f"Unknown dataset `{dataset_name}`. Choices: {sorted(registered_datasets)}")

    trainset, valset, testset = registered_datasets[dataset_name](**dataset_kwargs)
    split_ids = split_ids_for_examples(dataset_name, trainset, valset, testset)

    payload = {
        "created_at": utc_timestamp(),
        "dataset": dataset_name,
        "dataset_kwargs": dataset_kwargs,
        "counts": {
            "train": len(trainset),
            "val": len(valset),
            "test": len(testset),
        },
        "train_ids": split_ids["train"],
        "val_ids": split_ids["val"],
        "test_ids": split_ids["test"],
    }
    write_json(str(out_path), payload)
    print(json.dumps({"output": str(out_path), "counts": payload["counts"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
