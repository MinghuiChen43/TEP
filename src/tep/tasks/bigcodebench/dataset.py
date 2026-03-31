import random
from typing import List, Optional, Tuple

from datasets import load_dataset

from tep import Example


def _build_examples(raw_data) -> List[Example]:
    return [
        Example(
            question=ex["instruct_prompt"],
            code=ex["code_prompt"] + ex["canonical_solution"],
            unit_tests=ex["test"],
            task_id=ex["task_id"],
            entry_point="task_func",
        ).with_inputs("question")
        for ex in raw_data
    ]


def _load_bigcodebench_split(split: str):
    try:
        return load_dataset("bigcode/bigcodebench", split=split)
    except Exception as err:
        err_name = type(err).__name__.lower()
        err_text = str(err).lower()
        if "unexpectedsplits" not in err_name and "unexpectedsplits" not in err_text:
            raise
        # Some datasets versions expose additional generated split metadata; bypass verification.
        return load_dataset(
            "bigcode/bigcodebench",
            split=split,
            verification_mode="no_checks",
        )


def _legacy_split(examples: List[Example], train_size: int, seed: int) -> Tuple[List[Example], List[Example], List[Example]]:
    n_total = len(examples)
    n_train_pool = max(0, min(int(train_size), n_total))
    splits = ["train"] * n_train_pool + ["test"] * (n_total - n_train_pool)
    rng = random.Random(seed)
    rng.shuffle(splits)

    train_val = [ex for ex, tag in zip(examples, splits) if tag == "train"]
    testset = [ex for ex, tag in zip(examples, splits) if tag == "test"]

    if len(train_val) >= 20:
        split_idx = int(len(train_val) * 0.95)
    elif len(train_val) > 0:
        split_idx = len(train_val) - 1
    else:
        split_idx = 0

    trainset = train_val[:split_idx]
    valset = train_val[split_idx:]
    return trainset, valset, testset


def _sample_without_replacement(items: List[Example], n: int, rng: random.Random) -> List[Example]:
    n = max(0, min(int(n), len(items)))
    if n == len(items):
        return list(items)
    if n == 0:
        return []
    idx = list(range(len(items)))
    rng.shuffle(idx)
    idx = sorted(idx[:n])
    return [items[i] for i in idx]


def dataset_engine(
    train_size: Optional[int] = None,
    val_size: Optional[int] = None,
    test_size: Optional[int] = None,
    seed: int = 42,
    dataset_split_mode: str = "legacy",
    base_train_pool_size: int = 1000,
    **kwargs,
) -> Tuple[List[Example], List[Example], List[Example]]:
    """
    Load and prepare the BigCodeBench dataset as train/val/test splits.

    Args:
        train_size (int, optional):
            - legacy mode: train-pool size (default 1000).
            - test mode: target train size (default 500).
        val_size (int, optional): Target validation size in test mode (default 25).
        test_size (int, optional): Target test size in test mode (default 70).
        seed (int): Random seed for reproducibility. Defaults to 42.
        dataset_split_mode (str): Dataset partition recipe. Use "legacy" (default)
            for the original split or "test" for the fixed 500/25/70 benchmark split.
        base_train_pool_size (int): Base train-pool size used before downsampling
            the fixed benchmark split (default 1000).

    Returns:
        Tuple[List[Example], List[Example], List[Example]]: trainset, valset, testset
    """
    raw_data = _load_bigcodebench_split("v0.1.3")
    examples = _build_examples(raw_data)

    split_mode_norm = str(dataset_split_mode or "legacy").strip().lower()
    uses_fixed_test_split = split_mode_norm in {
        "test",
        "fixed_test_split",
        "benchmark",
    }

    if not uses_fixed_test_split:
        effective_train_size = 1000 if train_size is None else int(train_size)
        return _legacy_split(examples, train_size=effective_train_size, seed=seed)

    # Fixed benchmark split mode:
    # 1) Build the same canonical split pool as legacy (base train pool=1000 by default).
    # 2) Proportionally downsample each split to the fixed subsets (500/25/70 by default).
    base_trainset, base_valset, base_testset = _legacy_split(
        examples,
        train_size=int(base_train_pool_size),
        seed=seed,
    )

    target_train = 500 if train_size is None else int(train_size)
    target_val = 25 if val_size is None else int(val_size)
    target_test = 70 if test_size is None else int(test_size)

    rng = random.Random(seed)
    trainset = _sample_without_replacement(base_trainset, target_train, rng)
    valset = _sample_without_replacement(base_valset, target_val, rng)
    testset = _sample_without_replacement(base_testset, target_test, rng)
    return trainset, valset, testset


if __name__ == "__main__":
    trainset, valset, testset = dataset_engine()
    print(f"Loaded {len(trainset)} training, {len(valset)} validation, and {len(testset)} test examples.")
    print(trainset[0])
    # => 
    # Example({
    # 'question': 'Calculates the average of the sums of absolute differences between each pair of consecutive numbers ...', 
    # 'unit_tests': "import unittest\nfrom unittest.mock import patch\nfrom random import seed, shuffle\nimport itertools\nclass TestCases(unittest.TestCase):\n    ...", 
    # 'task_id': 'BigCodeBench/0', 
    # 'entry_point': 'task_func'
    # }) (input_keys={'question'})
