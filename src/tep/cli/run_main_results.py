import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[3]
BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH = (
    ROOT / "src" / "tep" / "tasks" / "bigcodebench" / "assets" / "prompt_init.json"
)

DATASETS = ("hotpotqa", "pubmed", "stark", "bigcodebench")

DATASET_TO_CONFIG = {
    "hotpotqa": "configs/hotpotqa_tep.yaml",
    "pubmed": "configs/pubmed_tep.yaml",
    "stark": "configs/stark_tep.yaml",
    "bigcodebench": "configs/bigcodebench_tep.yaml",
}

DATASET_TO_WORKFLOW = {dataset: dataset for dataset in DATASETS}

DATASET_MODELS = {
    "hotpotqa": "openrouter/openai/gpt-4o-mini",
    "pubmed": "openrouter/openai/gpt-4o",
    "stark": "openrouter/anthropic/claude-3-haiku",
    "bigcodebench": "openrouter/anthropic/claude-3-haiku",
}

DEFAULT_BACKWARD_MODELS = {
    "hotpotqa": "openrouter/openai/gpt-4o-mini",
    "pubmed": "openrouter/openai/gpt-4o",
    "stark": "openrouter/openai/gpt-4o-mini",
    "bigcodebench": "openrouter/openai/gpt-4o-mini",
}
BIGCODEBENCH_TEP_OVERRIDE_DEFAULTS = {
    "train_steps": 3,
    "train_examples_per_step": 3,
    "val_eval_size": 25,
    "val_check_interval": 1,
    "tep_free_phase_iters": 1,
    "tep_nudged_beta": 0.18,
    "tep_nudged_beta_decay": 0.95,
    "tep_evolution_population": 3,
    "tep_evolution_val_size": 25,
    "tep_evolution_case_budget": 3,
}
GENERIC_TEP_DEFAULTS = {
    "train_steps": 3,
    "train_examples_per_step": 4,
    "val_eval_size": 20,
    "val_check_interval": 2,
    "tep_free_phase_iters": 6,
    "tep_nudged_beta": 0.2,
    "tep_nudged_beta_decay": 0.9,
    "tep_evolution_population": 4,
    "tep_evolution_val_size": 20,
    "tep_evolution_case_budget": 3,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the main TEP experiments on the four benchmark datasets."
        )
    )
    parser.add_argument("--python_bin", default="/apps/anaconda3/bin/python3.13")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--run_name_prefix", default="tep_fourset_v1")
    parser.add_argument("--num_repeat", type=int, default=3)
    parser.add_argument(
        "--baseline_report_json",
        default="artifacts/alignment/textgrad_vs_tgsum_four_datasets_latest_fulltest.json",
        help="Existing report JSON with TextGrad/TextGrad+Sum metrics.",
    )
    parser.add_argument("--backward_model", default="")
    parser.add_argument("--tep_critic_model", default="")
    parser.add_argument("--feedback_mode", default="standard")
    parser.add_argument("--train_steps", type=int, default=3)
    parser.add_argument("--train_examples_per_step", type=int, default=4)
    parser.add_argument("--val_eval_size", type=int, default=20)
    parser.add_argument("--val_check_interval", type=int, default=2)
    parser.add_argument("--tep_free_phase_iters", type=int, default=6)
    parser.add_argument("--tep_free_phase_window", type=int, default=3)
    parser.add_argument("--tep_free_phase_var_epsilon", type=float, default=0.5)
    parser.add_argument("--tep_free_phase_target_score", type=float, default=8.0)
    parser.add_argument("--tep_temp_min", type=float, default=0.3)
    parser.add_argument("--tep_temp_max", type=float, default=0.9)
    parser.add_argument("--tep_nudged_beta", type=float, default=0.2)
    parser.add_argument("--tep_nudged_beta_decay", type=float, default=0.9)
    parser.add_argument("--tep_evolution_population", type=int, default=4)
    parser.add_argument("--tep_evolution_val_size", type=int, default=20)
    parser.add_argument("--tep_evolution_case_budget", type=int, default=3)
    parser.add_argument("--tep_prompt_max_chars", type=int, default=4000)
    parser.add_argument(
        "--proximal_prompt_edit",
        dest="proximal_prompt_edit",
        action="store_true",
        help="Keep TEP prompt updates only when validation improves.",
    )
    parser.add_argument(
        "--no_proximal_prompt_edit",
        dest="proximal_prompt_edit",
        action="store_false",
        help="Disable validation-gated proximal prompt edits in TEP.",
    )
    parser.set_defaults(proximal_prompt_edit=True)
    parser.add_argument(
        "--tep_task_specific_rubric",
        default=(
            "Task-Dependent Performance Assessment (1-5 per dimension):\n"
            "- functional_correctness\n"
            "- constraint_satisfaction\n"
            "- quality_indicators"
        ),
    )
    parser.add_argument("--max_train_examples", type=int, default=None)
    parser.add_argument("--final_val_eval_size", type=int, default=None)
    parser.add_argument("--final_split_eval_size", type=int, default=None)
    parser.add_argument(
        "--tune_searchable_components",
        dest="tune_searchable_components",
        action="store_true",
        help="Enable pre-tuning over component variable_search_space.",
    )
    parser.add_argument(
        "--no_tune_searchable_components",
        dest="tune_searchable_components",
        action="store_false",
        help="Disable pre-tuning over component variable_search_space.",
    )
    parser.set_defaults(tune_searchable_components=True)
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--reuse_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--output_json",
        default="artifacts/alignment/tep_vs_textgrad_sum_report.json",
    )
    parser.add_argument(
        "--output_csv",
        default="artifacts/alignment/tep_vs_textgrad_sum_report.csv",
    )
    return parser.parse_args()


def _selected_datasets(raw: str) -> List[str]:
    datasets = [d.strip() for d in str(raw).split(",") if d.strip()]
    bad = [d for d in datasets if d not in DATASETS]
    if bad:
        raise ValueError(f"Unsupported datasets: {bad}")
    if not datasets:
        raise ValueError("No datasets selected.")
    return datasets


def _dataset_cli_overrides(dataset: str) -> List[str]:
    if dataset == "hotpotqa":
        return [
            "--train_size",
            "1000",
            "--dev_size",
            "250",
            "--test_size",
            "100",
            "--seed",
            "1",
            "--subset",
            "distractor",
        ]
    if dataset == "pubmed":
        return [
            "--train_size",
            "500",
            "--seed",
            "42",
        ]
    if dataset == "stark":
        return [
            "--train_size",
            "495",
            "--val_size",
            "51",
            "--test_size",
            "96",
            "--seed",
            "42",
        ]
    if dataset == "bigcodebench":
        return [
            "--train_size",
            "500",
            "--val_size",
            "25",
            "--test_size",
            "70",
            "--seed",
            "42",
        ]
    raise ValueError(f"Unsupported dataset `{dataset}`")


def _env_for_dataset(dataset: str) -> Dict[str, str]:
    env = dict(os.environ)
    tdc_stub = "/tmp/tdc_stub"
    env["PYTHONPATH"] = (
        f"{tdc_stub}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else tdc_stub
    )

    model = DATASET_MODELS[dataset]
    env["OPENROUTER_DEFAULT_MODEL"] = model
    if dataset == "hotpotqa":
        env["HOTPOTQA_MODEL"] = model
    elif dataset == "pubmed":
        env["PUBMED_DEFAULT_MODEL"] = model
        env["PUBMED_MODEL_CANDIDATES"] = model
    elif dataset == "stark":
        env["STARK_MODEL"] = model
    elif dataset == "bigcodebench":
        env["BIGCODEBENCH_MODEL"] = model
        env.pop("TEP_LLM_MAX_TOKENS", None)
    return env


def _resolve_backward_model(dataset: str, args: argparse.Namespace) -> str:
    override = str(args.backward_model or "").strip()
    if override:
        return override
    return DEFAULT_BACKWARD_MODELS[dataset]


def _resolve_critic_model(args: argparse.Namespace) -> Optional[str]:
    critic = str(args.tep_critic_model or "").strip()
    return critic or None


def _resolve_dataset_tep_arg(
    *,
    dataset: str,
    arg_name: str,
    current_value: Any,
) -> Any:
    if dataset != "bigcodebench":
        return current_value
    generic_default = GENERIC_TEP_DEFAULTS.get(arg_name)
    if generic_default is None:
        return current_value
    if current_value != generic_default:
        return current_value
    return BIGCODEBENCH_TEP_OVERRIDE_DEFAULTS[arg_name]


def _metrics_path(dataset: str, run_name: str) -> Path:
    workflow_name = DATASET_TO_WORKFLOW[dataset]
    return ROOT / "outputs" / "eval" / dataset / workflow_name / run_name / "test_metrics.json"


def _train_cmd(dataset: str, run_name: str, args: argparse.Namespace) -> List[str]:
    backward_model = _resolve_backward_model(dataset, args)
    train_steps = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="train_steps",
        current_value=int(args.train_steps),
    )
    train_examples_per_step = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="train_examples_per_step",
        current_value=int(args.train_examples_per_step),
    )
    val_eval_size = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="val_eval_size",
        current_value=int(args.val_eval_size),
    )
    val_check_interval = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="val_check_interval",
        current_value=int(args.val_check_interval),
    )
    tep_free_phase_iters = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_free_phase_iters",
        current_value=int(args.tep_free_phase_iters),
    )
    tep_nudged_beta = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_nudged_beta",
        current_value=float(args.tep_nudged_beta),
    )
    tep_nudged_beta_decay = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_nudged_beta_decay",
        current_value=float(args.tep_nudged_beta_decay),
    )
    tep_evolution_population = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_evolution_population",
        current_value=int(args.tep_evolution_population),
    )
    tep_evolution_val_size = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_evolution_val_size",
        current_value=int(args.tep_evolution_val_size),
    )
    tep_evolution_case_budget = _resolve_dataset_tep_arg(
        dataset=dataset,
        arg_name="tep_evolution_case_budget",
        current_value=int(args.tep_evolution_case_budget),
    )
    cmd = [
        args.python_bin,
        str(ROOT / "src" / "tep" / "cli" / "train.py"),
        DATASET_TO_CONFIG[dataset],
        "--dataset",
        dataset,
        "--workflow_name",
        DATASET_TO_WORKFLOW[dataset],
        "--run_name",
        run_name,
        "--num_repeat",
        str(int(args.num_repeat)),
        "--optimization_mode",
        "tep",
        "--feedback_mode",
        str(args.feedback_mode),
        "--backward_model",
        backward_model,
        "--train_steps",
        str(int(train_steps)),
        "--train_examples_per_step",
        str(int(train_examples_per_step)),
        "--val_eval_size",
        str(int(val_eval_size)),
        "--val_check_interval",
        str(int(val_check_interval)),
        "--tep_free_phase_iters",
        str(int(tep_free_phase_iters)),
        "--tep_free_phase_window",
        str(int(args.tep_free_phase_window)),
        "--tep_free_phase_var_epsilon",
        str(float(args.tep_free_phase_var_epsilon)),
        "--tep_free_phase_target_score",
        str(float(args.tep_free_phase_target_score)),
        "--tep_temp_min",
        str(float(args.tep_temp_min)),
        "--tep_temp_max",
        str(float(args.tep_temp_max)),
        "--tep_nudged_beta",
        str(float(tep_nudged_beta)),
        "--tep_nudged_beta_decay",
        str(float(tep_nudged_beta_decay)),
        "--tep_evolution_population",
        str(int(tep_evolution_population)),
        "--tep_evolution_val_size",
        str(int(tep_evolution_val_size)),
        "--tep_evolution_case_budget",
        str(int(tep_evolution_case_budget)),
        "--tep_prompt_max_chars",
        str(int(args.tep_prompt_max_chars)),
        "--tep_task_specific_rubric",
        str(args.tep_task_specific_rubric),
        *_dataset_cli_overrides(dataset),
    ]
    critic_model = _resolve_critic_model(args)
    if critic_model:
        cmd.extend(["--tep_critic_model", critic_model])
    if args.max_train_examples is not None and int(args.max_train_examples) > 0:
        cmd.extend(["--max_train_examples", str(int(args.max_train_examples))])
    if args.final_val_eval_size is not None and int(args.final_val_eval_size) > 0:
        cmd.extend(["--final_val_eval_size", str(int(args.final_val_eval_size))])
    if args.final_split_eval_size is not None and int(args.final_split_eval_size) > 0:
        cmd.extend(["--final_split_eval_size", str(int(args.final_split_eval_size))])
    if args.tune_searchable_components:
        cmd.append("--tune_searchable_components")
    else:
        cmd.append("--no_tune_searchable_components")
    if args.proximal_prompt_edit:
        cmd.append("--proximal_prompt_edit")
    else:
        cmd.append("--no_proximal_prompt_edit")
    if dataset == "bigcodebench" and BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH.exists():
        cmd.extend(["--system_state_dict_path", str(BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH)])
    return cmd


def _run_command(cmd: List[str], env: Dict[str, str], dry_run: bool) -> Dict[str, str]:
    if dry_run:
        return {"status": "dry_run", "error": ""}
    try:
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
        return {"status": "ok", "error": ""}
    except subprocess.CalledProcessError as err:
        return {"status": "error", "error": str(err)}


def _load_metrics(path: Path) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "mean": float(payload.get("mean")),
        "std": float(payload.get("std")),
    }


def _load_baseline_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows") or []
    if not isinstance(rows, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        dataset = str(row.get("dataset") or "").strip()
        if not dataset:
            continue
        out[dataset] = row
    return out


def _baseline_pct(row: Dict[str, Any], method: str) -> Optional[float]:
    if method == "textgrad":
        if row.get("textgrad_mean_pct") is not None:
            return float(row["textgrad_mean_pct"])
        if row.get("textgrad_mean") is not None:
            return 100.0 * float(row["textgrad_mean"])
        return None
    if method == "textgrad_sum":
        if row.get("textgrad_sum_mean_pct") is not None:
            return float(row["textgrad_sum_mean_pct"])
        if row.get("textgrad_sum_mean") is not None:
            return 100.0 * float(row["textgrad_sum_mean"])
        return None
    return None


def _write_outputs(rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    out_json = ROOT / args.output_json
    out_csv = ROOT / args.output_csv
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_name_prefix": args.run_name_prefix,
        "baseline_report_json": str(args.baseline_report_json),
        "rows": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    fields = [
        "dataset",
        "metric_name",
        "status",
        "run_name",
        "tep_mean",
        "tep_std",
        "tep_mean_pct",
        "tep_std_pct",
        "textgrad_mean_pct",
        "textgrad_sum_mean_pct",
        "best_textgrad_family_pct",
        "delta_vs_textgrad_pct_points",
        "delta_vs_textgrad_sum_pct_points",
        "delta_vs_best_baseline_pct_points",
        "winner_among_three",
        "metrics_path",
        "error",
        "command",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})

    print(json.dumps({"output_json": str(out_json), "output_csv": str(out_csv)}, indent=2))


def main() -> None:
    args = _parse_args()
    datasets = _selected_datasets(args.datasets)
    baseline_rows = _load_baseline_rows(ROOT / args.baseline_report_json)
    rows: List[Dict[str, Any]] = []

    for dataset in datasets:
        run_name = f"{args.run_name_prefix}_{dataset}"
        metrics_path = _metrics_path(dataset, run_name)
        cmd = _train_cmd(dataset, run_name, args)
        env = _env_for_dataset(dataset)

        row: Dict[str, Any] = {
            "dataset": dataset,
            "metric_name": (
                str((baseline_rows.get(dataset) or {}).get("metric_name"))
                if baseline_rows.get(dataset)
                else ""
            ),
            "status": "pending",
            "run_name": run_name,
            "metrics_path": str(metrics_path),
            "error": "",
            "command": " ".join(cmd),
        }
        rows.append(row)

        should_run = True
        if args.reuse_existing and metrics_path.exists():
            should_run = False

        print(f"[tep] [{dataset}] run={run_name}")
        print(" ".join(cmd))
        if should_run:
            result = _run_command(cmd=cmd, env=env, dry_run=args.dry_run)
        else:
            result = {"status": "ok_cached", "error": ""}
        row["status"] = result["status"]
        row["error"] = result["error"]

        baseline_row = baseline_rows.get(dataset) or {}
        textgrad_pct = _baseline_pct(baseline_row, "textgrad")
        textgrad_sum_pct = _baseline_pct(baseline_row, "textgrad_sum")
        row["textgrad_mean_pct"] = textgrad_pct
        row["textgrad_sum_mean_pct"] = textgrad_sum_pct

        has_metrics = metrics_path.exists()
        if has_metrics and row["status"] == "error":
            row["status"] = "error_with_metrics"

        if has_metrics and row["status"] in {"ok", "ok_cached", "dry_run", "error_with_metrics"}:
            m = _load_metrics(metrics_path)
            tep_mean = float(m["mean"])
            tep_std = float(m["std"])
            tep_mean_pct = 100.0 * tep_mean
            tep_std_pct = 100.0 * tep_std
            row["tep_mean"] = tep_mean
            row["tep_std"] = tep_std
            row["tep_mean_pct"] = tep_mean_pct
            row["tep_std_pct"] = tep_std_pct
            row["delta_vs_textgrad_pct_points"] = (
                None if textgrad_pct is None else tep_mean_pct - textgrad_pct
            )
            row["delta_vs_textgrad_sum_pct_points"] = (
                None if textgrad_sum_pct is None else tep_mean_pct - textgrad_sum_pct
            )

            baseline_candidates = [
                x for x in (textgrad_pct, textgrad_sum_pct) if x is not None and (not isinstance(x, float) or not (x != x))
            ]
            best_baseline = max(baseline_candidates) if baseline_candidates else None
            row["best_textgrad_family_pct"] = best_baseline
            row["delta_vs_best_baseline_pct_points"] = (
                None if best_baseline is None else tep_mean_pct - best_baseline
            )

            winners = [
                ("textgrad", textgrad_pct),
                ("textgrad_sum", textgrad_sum_pct),
                ("tep", tep_mean_pct),
            ]
            valid_winners = [(name, val) for name, val in winners if val is not None]
            if valid_winners:
                row["winner_among_three"] = max(valid_winners, key=lambda x: x[1])[0]
        else:
            row["tep_mean"] = None
            row["tep_std"] = None
            row["tep_mean_pct"] = None
            row["tep_std_pct"] = None
            row["best_textgrad_family_pct"] = None
            row["delta_vs_textgrad_pct_points"] = None
            row["delta_vs_textgrad_sum_pct_points"] = None
            row["delta_vs_best_baseline_pct_points"] = None
            row["winner_among_three"] = None
            if row["status"] == "error" and not args.continue_on_error:
                _write_outputs(rows, args)
                return

    _write_outputs(rows, args)


if __name__ == "__main__":
    main()
