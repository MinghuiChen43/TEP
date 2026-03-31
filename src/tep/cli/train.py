import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import itertools
import json
import math
import os
import os.path as osp
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml
try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        return False

# Ensure package source root is importable.
SRC_DIR = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tep.runtime.registry import registered_datasets, registered_workflows
from tep.runtime.prompt_state import (
    collect_trainable_components as _shared_collect_trainable_components,
    load_prompt_state_dict as _shared_load_prompt_state_dict,
    restore_prompts as _shared_restore_prompts,
)
from tep.runtime.split_utils import (
    apply_split_manifest,
    apply_train_subset_manifest,
    read_json,
)
from tep import eval_system, get_llm_output, setup_logger


BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH = (
    PACKAGE_DIR / "tasks" / "bigcodebench" / "assets" / "prompt_init.json"
)
BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH = (
    PACKAGE_DIR / "tasks" / "bigcodebench" / "assets" / "split_seed42_500_25_70.json"
)

DEFAULT_SUMMARIZATION_PROMPT = (
    "You summarize downstream optimization feedback for upstream prompt updates. "
    "Return 3-5 concise bullets that preserve actionable error patterns, constraints, "
    "and metric-relevant details. Apply Uniform Information Density Principles."
)
UID_SUMMARIZATION_SUFFIX = "Apply Uniform Information Density Principles."

TEP_TASK_INDEPENDENT_RUBRIC = (
    "Task-Independent Quality Assessment (1-5 per dimension):\n"
    "- structural_clarity\n"
    "- completeness\n"
    "- consistency\n"
    "- context_integration\n"
    "- reasoning_transparency\n"
    "- format_compliance\n"
)
TEP_TASK_DEPENDENT_DEFAULT_RUBRIC = (
    "Task-Dependent Performance Assessment (1-5 per dimension):\n"
    "- functional_correctness\n"
    "- constraint_satisfaction\n"
    "- quality_indicators\n"
)
TEP_TASK_DEPENDENT_BIGCODEBENCH_RUBRIC = (
    "Task-Dependent Performance Assessment for code synthesis (1-5 per dimension):\n"
    "- hidden_test_alignment\n"
    "- function_signature_and_contract_adherence\n"
    "- edge_case_coverage_and_robustness\n"
    "- side_effect_and_dependency_control\n"
)
TEP_INDEP_WEIGHTS = {
    "structural_clarity": 0.20,
    "completeness": 0.20,
    "consistency": 0.15,
    "context_integration": 0.15,
    "reasoning_transparency": 0.15,
    "format_compliance": 0.15,
}
TEP_DEP_KEYS = (
    "functional_correctness",
    "constraint_satisfaction",
    "quality_indicators",
)
BIGCODEBENCH_TEP_RUN_DEFAULTS = {
    "tep_free_phase_iters": 1,
    "train_steps": 2,
    "train_examples_per_step": 3,
    "val_eval_size": 25,
    "val_check_interval": 1,
    "tep_nudged_beta": 0.18,
    "tep_nudged_beta_decay": 0.95,
    "tep_evolution_population": 2,
    "tep_evolution_val_size": 25,
    "tep_evolution_case_budget": 2,
}
BIGCODEBENCH_TEP_PARALLEL_WORKERS = 3
GENERIC_TEP_RUN_DEFAULTS = {
    "tep_free_phase_iters": 6,
    "train_steps": 3,
    "train_examples_per_step": 4,
    "val_eval_size": 20,
    "val_check_interval": 2,
    "tep_nudged_beta": 0.2,
    "tep_nudged_beta_decay": 0.9,
    "tep_evolution_population": 4,
    "tep_evolution_val_size": 20,
    "tep_evolution_case_budget": 3,
}
BIGCODEBENCH_TEP_ALLOWED_FAILURE_CATEGORIES = (
    "signature_or_contract_mismatch, output_format_leakage, boundary_or_off_by_one, "
    "empty_or_singleton_case, ordering_or_stability, duplicates_or_deduping, "
    "invalid_input_handling, mutation_or_state_leakage, nondeterminism, "
    "hidden_test_robustness, complexity_or_resource_blowup"
)
BIGCODEBENCH_TEP_FORBIDDEN_TOPICS = (
    "APIs, CLI, docs, comments, logging, architecture, modularity, extensibility, "
    "design patterns, packaging, CI/CD, deployment, monitoring, stakeholders, KPIs, "
    "security programs, or other unrelated boilerplate"
)
BIGCODEBENCH_FREE_PHASE_RUBRICS = {
    "code_generator": (
        "BigCodeBench free phase. Weak local review only.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: exact `task_func` contract, Python solution, and code-block-only output.\n"
        "- constraint_satisfaction: solve only the stated task; do not ask for unrelated API, CLI, docs, logging, CI, architecture, or modularity work.\n"
        "- quality_indicators: short, direct, benchmark-focused guidance that cues boundary cases and robust correctness in abstract terms.\n"
        "Feedback rules:\n"
        "- Judge only this node and its local I/O; do not optimize for downstream repair or held-out pass rate.\n"
        "- Prefer tiny edits that remove drift or sharpen contract focus.\n"
        "- Abstract failure patterns; do not mention example-specific domains, file types, protocols, products, or literals.\n"
    ),
    "unit_test_generator": (
        "BigCodeBench free phase. Weak local review only.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: valid deterministic `unittest` code with code-block-only output.\n"
        "- constraint_satisfaction: tests target semantic, boundary, and contract bugs rather than style or implementation-detail preferences.\n"
        "- quality_indicators: high bug-finding density, low boilerplate, abstract edge-case guidance, and no invented domains.\n"
        "Feedback rules:\n"
        "- Judge only this node and its local I/O; do not infer hidden failures from downstream outcomes.\n"
        "- Prefer tiny edits that improve test signal and remove irrelevant asks.\n"
        "- Abstract failure patterns; do not mention example-specific domains, file types, protocols, products, or literals.\n"
    ),
    "final_code_generator": (
        "BigCodeBench free phase. Weak local review only.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: clearly uses tests and execution feedback to repair code.\n"
        "- constraint_satisfaction: preserve required signature and intended behavior; avoid broad rewrites.\n"
        "- quality_indicators: minimal-patch bias, precise repair focus, and no unrelated boilerplate.\n"
        "Feedback rules:\n"
        "- Judge only this repair prompt and local I/O; do not optimize for unseen failures beyond the observed repair setting.\n"
        "- Prefer tiny edits that strengthen repair focus and reduce drift.\n"
        "- Abstract failure patterns; do not mention example-specific domains, file types, protocols, products, or literals.\n"
    ),
}
BIGCODEBENCH_NUDGED_PHASE_RUBRICS = {
    "code_generator": (
        "BigCodeBench nudged phase. Optimize for held-out pass-rate improvement.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: likely to raise held-out pass rate through stronger contract fidelity, output compliance, boundary handling, and side-effect control.\n"
        "- constraint_satisfaction: convert evidence into abstract failure categories only; no example-specific domains, file types, protocols, products, or literals.\n"
        "- quality_indicators: strong drift control; penalize boilerplate about APIs, CLI, docs, logging, architecture, modularity, extensibility, CI, deployment, monitoring, or stakeholders.\n"
        "Feedback rules:\n"
        "- Use traces only to infer abstract categories such as "
        f"{BIGCODEBENCH_TEP_ALLOWED_FAILURE_CATEGORIES}.\n"
        "- Prefer minimal edits with clear held-out payoff.\n"
    ),
    "unit_test_generator": (
        "BigCodeBench nudged phase. Optimize for held-out pass-rate improvement.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: generated tests are likely to expose bug classes that held-out tests also check.\n"
        "- constraint_satisfaction: cover semantic gaps, edge cases, invariants, and regressions without overconstraining irrelevant implementation details.\n"
        "- quality_indicators: deterministic `unittest` tests with high bug-finding density, low boilerplate, and abstract failure coverage.\n"
        "Feedback rules:\n"
        "- Reward contract violations, boundary cases, state leakage, ordering bugs, and invalid-input behavior only when implied by spec.\n"
        "- Penalize domain leakage, invented requirements, and unnecessary scaffolding.\n"
    ),
    "final_code_generator": (
        "BigCodeBench nudged phase. Optimize for held-out pass-rate improvement.\n"
        "Interpret `task_dependent` keys as:\n"
        "- functional_correctness: prompt is likely to fix the bug class behind failures and nearby held-out variants.\n"
        "- constraint_satisfaction: minimize regressions on already-correct behavior while preserving signature and required output format.\n"
        "- quality_indicators: precise minimal repair, abstract failure categories only, and strong anti-drift behavior.\n"
        "Feedback rules:\n"
        "- Reward edits that bias repair toward contract adherence, boundary handling, invariant preservation, side-effect control, and held-out robustness.\n"
        "- Penalize broad rewrites, architecture chatter, and style-only changes.\n"
    ),
}
BIGCODEBENCH_REWRITE_POLICIES = {
    "code_generator": (
        "- Allowed mutation types: tighten contract focus, remove irrelevant boilerplate, "
        "strengthen boundary-case robustness cues, strengthen output-format compliance.\n"
    ),
    "unit_test_generator": (
        "- Allowed mutation types: strengthen deterministic unittest focus, improve bug-finding density, "
        "remove invented requirements, strengthen abstract edge-case coverage.\n"
    ),
    "final_code_generator": (
        "- Allowed mutation types: strengthen minimal-patch repair, reinforce signature preservation, "
        "reinforce root-cause fixing, remove broad rewrite language.\n"
    ),
}


def _is_bigcodebench_dataset(dataset: Optional[str]) -> bool:
    return str(dataset or "").strip().lower() == "bigcodebench"


def _resolve_bigcodebench_phase_rubric(phase: str, component_name: str) -> str:
    phase_norm = str(phase or "").strip().lower()
    component_key = str(component_name or "").strip()
    if phase_norm == "free":
        return BIGCODEBENCH_FREE_PHASE_RUBRICS.get(component_key, "")
    return BIGCODEBENCH_NUDGED_PHASE_RUBRICS.get(component_key, "")


def _resolve_bigcodebench_rewrite_policy(component_name: str, phase: str) -> str:
    component_key = str(component_name or "").strip()
    phase_norm = str(phase or "").strip().lower()
    phase_instruction = (
        "Free phase rewrite policy: keep changes weak, local, and role-preserving.\n"
        if phase_norm == "free"
        else "Nudged phase rewrite policy: optimize for held-out pass-rate lift while remaining abstract and conservative.\n"
    )
    return (
        "This is a GLOBAL prompt reused across many BigCodeBench tasks.\n"
        f"{phase_instruction}"
        "Do not import concrete task domains from the current example or failure trace.\n"
        "Preserve the component role exactly.\n"
        f"{BIGCODEBENCH_REWRITE_POLICIES.get(component_key, '')}"
        f"- Forbidden topics: {BIGCODEBENCH_TEP_FORBIDDEN_TOPICS}.\n"
        "- Make one main change, or two tightly coupled changes at most.\n"
    )


def _resolve_prompt_soft_cap(
    *,
    dataset: Optional[str],
    current_prompt: str,
    max_chars: int,
) -> int:
    if not _is_bigcodebench_dataset(dataset):
        return min(max_chars, max(320, int(len(str(current_prompt or "")) * 3.0)))
    current_len = len(str(current_prompt or ""))
    return min(max_chars, max(220, min(current_len + 180, int(max(220, current_len * 1.6)))))


def _ensure_textgrad_importable():
    try:
        import textgrad as tg  # type: ignore
    except ImportError:
        vendored = PACKAGE_DIR / "vendor" / "textgrad"
        if vendored.exists():
            sys.path.insert(0, str(vendored))
        import textgrad as tg  # type: ignore
    return tg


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
    if (
        args.get("dataset") == "bigcodebench"
        and not args.get("system_state_dict_path")
        and BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH.exists()
    ):
        args["system_state_dict_path"] = str(BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH)
    return args


def _apply_bigcodebench_tep_run_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not (
        _is_bigcodebench_dataset(getattr(args, "dataset", None))
        and str(getattr(args, "optimization_mode", "")).strip().lower() == "tep"
    ):
        return args
    for key, optimized_value in BIGCODEBENCH_TEP_RUN_DEFAULTS.items():
        current_value = getattr(args, key, None)
        if current_value == GENERIC_TEP_RUN_DEFAULTS.get(key):
            setattr(args, key, optimized_value)
    return args


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Train TEP workflow prompts on train and select the best prompts on val."
    )
    parser.add_argument("config", nargs="?", help="YAML config path (optional)")

    parser.add_argument("--run_name", default="tep_train")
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

    parser.add_argument("--output_dir", default="outputs/train")
    parser.add_argument("--dotenv_path", default=".env")
    parser.add_argument("--max_sample_workers", type=int, default=4)
    parser.add_argument("--max_eval_workers", type=int, default=4)

    # Training knobs.
    parser.add_argument("--train_steps", type=int, default=3)
    parser.add_argument("--train_examples_per_step", type=int, default=4)
    parser.add_argument("--max_train_examples", type=int, default=None)
    parser.add_argument("--val_eval_size", type=int, default=20)
    parser.add_argument("--val_check_interval", type=int, default=2)
    parser.add_argument(
        "--final_val_eval_size",
        type=int,
        default=None,
        help="Cap examples for final val_metrics.json evaluation (default: full val set).",
    )
    parser.add_argument(
        "--final_split_eval_size",
        type=int,
        default=None,
        help="Cap examples for final <split>_metrics.json evaluation (default: full split set).",
    )
    parser.add_argument(
        "--optimization_mode",
        choices=["component_wise", "joint_sinks", "global_stepwise", "tep"],
        default="global_stepwise",
    )
    parser.add_argument(
        "--feedback_mode",
        choices=["standard", "summarization"],
        default="standard",
        help=(
            "Feedback mode for TextGrad updates. `summarization` performs reverse-order "
            "layer feedback with iterative summary rollups."
        ),
    )
    parser.add_argument(
        "--feedback_summary_system_prompt",
        default=DEFAULT_SUMMARIZATION_PROMPT,
        help="System prompt used to summarize downstream layer feedback in summarization mode.",
    )
    parser.add_argument(
        "--feedback_summary_suffix",
        default=UID_SUMMARIZATION_SUFFIX,
        help="Short suffix appended to summarization prompt when missing.",
    )
    parser.add_argument(
        "--feedback_summary_max_chars",
        type=int,
        default=1200,
        help="Maximum size for carried feedback summary text between layers.",
    )
    parser.add_argument(
        "--tune_searchable_components",
        dest="tune_searchable_components",
        action="store_true",
        help="Run global search over component variable_search_space before prompt tuning.",
    )
    parser.add_argument(
        "--no_tune_searchable_components",
        dest="tune_searchable_components",
        action="store_false",
        help="Skip global search over component variable_search_space.",
    )
    parser.set_defaults(tune_searchable_components=True)
    parser.add_argument(
        "--hyperparam_search_size",
        type=int,
        default=50,
        help="Number of train examples used for global hyperparameter search.",
    )
    parser.add_argument("--backward_model", default=None)
    parser.add_argument(
        "--tep_critic_model",
        default=None,
        help=(
            "Model used for TEP local critics/update operators. "
            "Defaults to --backward_model when omitted."
        ),
    )
    parser.add_argument(
        "--tep_task_specific_rubric",
        default=TEP_TASK_DEPENDENT_DEFAULT_RUBRIC,
        help="Task-specific local-critic rubric prompt used by TEP.",
    )
    parser.add_argument(
        "--tep_free_phase_iters",
        type=int,
        default=6,
        help="Maximum local refinement iterations per component in TEP free phase.",
    )
    parser.add_argument(
        "--tep_free_phase_window",
        type=int,
        default=3,
        help="Window size for free-phase score-stabilization checks.",
    )
    parser.add_argument(
        "--tep_free_phase_var_epsilon",
        type=float,
        default=0.5,
        help="Convergence threshold on score variance for TEP free phase.",
    )
    parser.add_argument(
        "--tep_free_phase_target_score",
        type=float,
        default=8.0,
        help="Early-stop score target in TEP free phase (0-10 scale).",
    )
    parser.add_argument(
        "--tep_temp_min",
        type=float,
        default=0.3,
        help="Lower bound of random temperature range for TEP local refinement.",
    )
    parser.add_argument(
        "--tep_temp_max",
        type=float,
        default=0.9,
        help="Upper bound of random temperature range for TEP local refinement.",
    )
    parser.add_argument(
        "--tep_nudged_beta",
        type=float,
        default=0.2,
        help="Initial nudging strength used in TEP phase 2 prompt evolution.",
    )
    parser.add_argument(
        "--tep_nudged_beta_decay",
        type=float,
        default=0.9,
        help="Per-step decay for nudging strength in TEP phase 2.",
    )
    parser.add_argument(
        "--tep_evolution_population",
        type=int,
        default=4,
        help="Prompt candidates evaluated per component update in TEP evolution.",
    )
    parser.add_argument(
        "--tep_evolution_val_size",
        type=int,
        default=20,
        help="Validation subset size used for TEP evolutionary candidate selection.",
    )
    parser.add_argument(
        "--tep_evolution_case_budget",
        type=int,
        default=3,
        help="Number of low-score trajectories summarized for TEP prompt evolution.",
    )
    parser.add_argument(
        "--tep_prompt_max_chars",
        type=int,
        default=4000,
        help="Hard limit for evolved prompt length in TEP.",
    )
    parser.add_argument(
        "--proximal_prompt_edit",
        dest="proximal_prompt_edit",
        action="store_true",
        help=(
            "For TEP only, keep a prompt update only if it strictly improves validation "
            "performance over the current prompt."
        ),
    )
    parser.add_argument(
        "--no_proximal_prompt_edit",
        dest="proximal_prompt_edit",
        action="store_false",
        help="Disable per-update validation gating for TEP prompt edits.",
    )
    parser.set_defaults(proximal_prompt_edit=True)
    parser.add_argument(
        "--llm_max_tokens",
        type=int,
        default=None,
        help="Override max tokens per LiteLLM generation call (sets TEP_LLM_MAX_TOKENS).",
    )
    parser.add_argument(
        "--skip_final_eval",
        action="store_true",
        help="Skip final split/val evaluations and reuse best val snapshot for metrics files.",
    )

    # Kept for backwards-compat with eval configs; unused in this script.
    parser.add_argument("--system_state_dict_path", default=None)

    args = vars(parser.parse_args())

    config_path = args.get("config")
    if config_path and config_path.endswith(".yaml"):
        cfg = _load_yaml(config_path)
        # CLI flags override config keys.
        for k, v in cfg.items():
            if k in args:
                if args[k] == parser.get_default(k):
                    args[k] = v
            else:
                # Allow dataset-specific YAML keys to pass through to dataset_engine.
                args[k] = v

    # Normalize "null"/"None" strings
    for k, v in list(args.items()):
        if isinstance(v, str) and v.strip().lower() in {"none", "null"}:
            args[k] = None

    args = _apply_dataset_specific_defaults(args)

    return argparse.Namespace(**args)


def _json_preview(obj: Any, max_chars: int = 1200) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        text = str(obj)
    if len(text) > max_chars:
        return text[:max_chars] + "... [truncated]"
    return text


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _mean_score(system, dataset: Sequence[Any]) -> float:
    results = system.evaluate_multiple(dataset, return_pred=False)
    scores: List[float] = []
    for score in results:
        val = _safe_float(score)
        if not math.isnan(val):
            scores.append(val)
    if not scores:
        return float("nan")
    return sum(scores) / len(scores)


def _sample_subset(rows: Sequence[Any], rng: random.Random, n: int) -> List[Any]:
    if n is None or n <= 0 or n >= len(rows):
        return list(rows)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    return [rows[i] for i in idx[:n]]


def _snapshot_prompts(trainable_components: Sequence[Tuple[str, Any, Any]]) -> Dict[str, str]:
    return {name: prompt_var.value for name, _, prompt_var in trainable_components}


def _write_json_artifact(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _write_training_progress(
    *,
    run_dir: str,
    history: Sequence[Dict[str, Any]],
    best_prompts: Dict[str, str],
    best_val: float,
    tune_history: Sequence[Dict[str, Any]],
    searchable_snapshot_before: Dict[str, Any],
    searchable_snapshot_after: Dict[str, Any],
    status: str,
    note: str = "",
) -> None:
    run_path = Path(run_dir)
    _write_json_artifact(run_path / "train_history.json", list(history))
    _write_json_artifact(run_path / "best_prompts.json", dict(best_prompts))
    _write_json_artifact(
        run_path / "searchable_variables_before.json",
        dict(searchable_snapshot_before),
    )
    _write_json_artifact(
        run_path / "searchable_variables_after.json",
        dict(searchable_snapshot_after),
    )
    _write_json_artifact(run_path / "hyperparam_tuning_history.json", list(tune_history))
    _write_json_artifact(
        run_path / "training_progress.json",
        {
            "status": str(status),
            "note": str(note or ""),
            "best_val": best_val,
            "history_entries": len(list(history)),
            "last_history_entry": history[-1] if history else None,
        },
    )


def _load_prompt_state_dict(path: str) -> Dict[str, str]:
    return _shared_load_prompt_state_dict(path)


def _restore_prompts(
    trainable_components: Sequence[Tuple[str, Any, Any]], prompt_values: Dict[str, str]
) -> None:
    _shared_restore_prompts(trainable_components, prompt_values)


def _evaluate_prompt_state(
    *,
    system: Any,
    trainable_components: Sequence[Tuple[str, Any, Any]],
    prompt_values: Dict[str, str],
    eval_set: Sequence[Any],
) -> float:
    original_prompts = _snapshot_prompts(trainable_components)
    _restore_prompts(trainable_components, prompt_values)
    try:
        return _mean_score(system, eval_set)
    finally:
        _restore_prompts(trainable_components, original_prompts)


def _select_best_prompt_update_subset(
    *,
    system: Any,
    trainable_components: Sequence[Tuple[str, Any, Any]],
    baseline_prompts: Dict[str, str],
    baseline_score: float,
    candidate_updates: Dict[str, str],
    eval_set: Sequence[Any],
) -> Tuple[Dict[str, str], float, List[str], List[Dict[str, Any]]]:
    ordered_names = [
        name
        for name, _component, _prompt_var in trainable_components
        if name in candidate_updates and candidate_updates[name] != baseline_prompts.get(name)
    ]
    best_prompts = dict(baseline_prompts)
    best_score = baseline_score
    best_subset: List[str] = []
    history: List[Dict[str, Any]] = []

    for subset_size in range(1, len(ordered_names) + 1):
        for subset_names in itertools.combinations(ordered_names, subset_size):
            prompt_state = dict(baseline_prompts)
            for name in subset_names:
                prompt_state[name] = candidate_updates[name]
            score = _evaluate_prompt_state(
                system=system,
                trainable_components=trainable_components,
                prompt_values=prompt_state,
                eval_set=eval_set,
            )
            history.append(
                {
                    "subset": list(subset_names),
                    "score": score,
                }
            )
            if _metric_improved(score, best_score):
                best_score = score
                best_prompts = prompt_state
                best_subset = list(subset_names)

    return best_prompts, best_score, best_subset, history


def _parallel_propose_prompt_updates(
    *,
    dataset: Optional[str],
    model: str,
    requests: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    if not requests:
        return {}

    results: Dict[str, str] = {}
    max_workers = min(BIGCODEBENCH_TEP_PARALLEL_WORKERS, len(requests))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_request = {
            executor.submit(
                _propose_prompt_update,
                dataset=dataset,
                model=model,
                component_name=req["component_name"],
                component_description=req["component_description"],
                current_prompt=req["current_prompt"],
                feedback=req["feedback"],
                phase=req["phase"],
                beta=req["beta"],
                max_chars=req["max_chars"],
                temperature=req["temperature"],
            ): req
            for req in requests
        }
        for future in as_completed(future_to_request):
            req = future_to_request[future]
            try:
                results[req["component_name"]] = str(future.result() or req["current_prompt"])
            except Exception:
                results[req["component_name"]] = str(req["current_prompt"])
    return results


def _parallel_propose_prompt_populations(
    *,
    dataset: Optional[str],
    evolution_model: str,
    requests: Sequence[Dict[str, Any]],
) -> Dict[str, List[str]]:
    if not requests:
        return {}

    results: Dict[str, List[str]] = {}
    max_workers = min(BIGCODEBENCH_TEP_PARALLEL_WORKERS, len(requests))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_request = {
            executor.submit(
                _propose_prompt_population,
                dataset=dataset,
                evolution_model=evolution_model,
                component_name=req["component_name"],
                component=req["component"],
                current_prompt=req["current_prompt"],
                beta=req["beta"],
                population=req["population"],
                failure_cases=req["failure_cases"],
                max_chars=req["max_chars"],
            ): req
            for req in requests
        }
        for future in as_completed(future_to_request):
            req = future_to_request[future]
            try:
                raw = future.result() or []
            except Exception:
                raw = []
            results[req["component_name"]] = [str(item) for item in raw if str(item).strip()]
    return results


def _build_terminal_feedback_instruction(
    *,
    component_name: str,
    component: Any,
    prompt_value: str,
    example: Any,
    score: float,
    prediction: Any,
    ground_fields: Sequence[str],
    prior_layer_feedback_summary: str = "",
) -> str:
    if hasattr(example, "to_dict"):
        example_dict = example.to_dict()
    else:
        example_dict = dict(example)
    ground_truth = {k: example_dict.get(k) for k in ground_fields}

    comp_inputs = component.traj.get("input", {}) if isinstance(component.traj, dict) else {}
    comp_outputs = component.traj.get("output", {}) if isinstance(component.traj, dict) else {}
    final_outputs = getattr(prediction, "outputs", {}) if prediction is not None else {}

    prior_block = ""
    if prior_layer_feedback_summary:
        prior_block = (
            "Summarized feedback from later layers (use this to refine upstream behavior):\n"
            f"{prior_layer_feedback_summary}\n\n"
        )

    return (
        "You are generating textual feedback to optimize a target component's SYSTEM PROMPT.\n"
        "The next user message is this component's raw output text.\n\n"
        f"Component name: {component_name}\n"
        f"Component description: {component.description}\n"
        f"Current component system prompt:\n{prompt_value}\n\n"
        f"{prior_block}"
        "Task snapshot (JSON, possibly truncated):\n"
        f"- component_inputs: {_json_preview(comp_inputs)}\n"
        f"- component_outputs: {_json_preview(comp_outputs)}\n"
        f"- final_system_outputs: {_json_preview(final_outputs)}\n"
        f"- ground_truth: {_json_preview(ground_truth)}\n"
        f"- current_task_score: {score}\n\n"
        "Provide concise, critical, actionable feedback that helps rewrite this component's "
        "SYSTEM PROMPT so future outputs improve final task performance.\n"
        "Do not solve the task. Do not output a rewritten prompt, only feedback."
    )


def _trim_text(value: Any, max_chars: int) -> str:
    text = str(value or "").strip()
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... [truncated]"


def _safe_json_object_call(
    *,
    prompt: str,
    model: str,
    max_new_tokens: int = 1200,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    try:
        response = get_llm_output(
            message=prompt,
            model=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            json_object=True,
        )
    except Exception:
        return {}
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def _coerce_score_1_to_5(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 3.0
    if math.isnan(v):
        return 3.0
    return max(1.0, min(5.0, v))


def _score_1_to_10_from_1_to_5(value: Any) -> float:
    v = _coerce_score_1_to_5(value)
    return ((v - 1.0) / 4.0) * 10.0


def _parse_tep_critic_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = payload if isinstance(payload, dict) else {}
    indep = payload.get("task_independent") or {}
    dep = payload.get("task_dependent") or {}
    actionable_feedback = str(payload.get("actionable_feedback") or "").strip()

    indep_score = 0.0
    for key, weight in TEP_INDEP_WEIGHTS.items():
        indep_score += float(weight) * _score_1_to_10_from_1_to_5(indep.get(key, 3))

    dep_scores = [_score_1_to_10_from_1_to_5(dep.get(k, 3)) for k in TEP_DEP_KEYS]
    dep_score = sum(dep_scores) / len(dep_scores) if dep_scores else 5.0

    provided_overall = payload.get("overall_score")
    try:
        overall_score = float(provided_overall)
    except Exception:
        overall_score = 0.6 * indep_score + 0.4 * dep_score
    if math.isnan(overall_score):
        overall_score = 0.6 * indep_score + 0.4 * dep_score
    overall_score = max(0.0, min(10.0, overall_score))

    return {
        "task_independent_score": indep_score,
        "task_dependent_score": dep_score,
        "overall_score": overall_score,
        "actionable_feedback": actionable_feedback,
        "raw": payload,
    }


def _example_to_dict(example: Any) -> Dict[str, Any]:
    if hasattr(example, "to_dict"):
        return example.to_dict()
    if isinstance(example, dict):
        return dict(example)
    return {}


def _select_ground_truth_fields(
    *,
    example_dict: Dict[str, Any],
    preferred_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    selected: Dict[str, Any] = {}
    keys = [str(k) for k in (preferred_keys or []) if str(k).strip()]
    if keys:
        for key in keys:
            selected[key] = example_dict.get(key)
        return selected

    fallback_keys = ("gd_answer", "groundtruth", "answer_ids")
    for key in fallback_keys:
        if key in example_dict:
            selected[key] = example_dict.get(key)
    return selected


def _component_traj_snapshot(component: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    traj = getattr(component, "traj", None)
    if not isinstance(traj, dict):
        return {}, {}
    return dict(traj.get("input") or {}), dict(traj.get("output") or {})


def _build_tep_local_critic_prompt(
    *,
    dataset: Optional[str],
    phase: str,
    component_name: str,
    component: Any,
    prompt_value: str,
    example: Any,
    prediction: Any,
    global_score: float,
    task_specific_rubric: str,
    ground_fields: Optional[Sequence[str]] = None,
) -> str:
    example_dict = _example_to_dict(example)
    ground_truth = _select_ground_truth_fields(
        example_dict=example_dict,
        preferred_keys=ground_fields,
    )
    comp_inputs, comp_outputs = _component_traj_snapshot(component)
    final_outputs = getattr(prediction, "outputs", {}) if prediction is not None else {}

    if phase == "free":
        phase_instruction = (
            "Free phase: score local quality and provide improvements without assuming downstream "
            "feedback chains."
        )
    else:
        phase_instruction = (
            "Nudged phase: incorporate global task alignment from final outputs and current task score."
        )

    rubric_text = task_specific_rubric
    if _is_bigcodebench_dataset(dataset):
        rubric_text = _resolve_bigcodebench_phase_rubric(
            phase=phase,
            component_name=component_name,
        ) or task_specific_rubric

    return (
        "You are a local quality assessor for a compound AI system node.\n"
        f"{phase_instruction}\n\n"
        f"Component name: {component_name}\n"
        f"Component description: {component.description}\n"
        f"Current system prompt:\n{prompt_value}\n\n"
        "Rubrics:\n"
        f"{TEP_TASK_INDEPENDENT_RUBRIC}\n"
        f"{rubric_text}\n\n"
        "Input Context (JSON, possibly truncated):\n"
        f"- node_inputs: {_json_preview(comp_inputs)}\n"
        f"- node_outputs: {_json_preview(comp_outputs)}\n"
        f"- final_outputs: {_json_preview(final_outputs)}\n"
        f"- ground_truth: {_json_preview(ground_truth)}\n"
        f"- task_score: {global_score}\n\n"
        "Calibration rule:\n"
        "- Align `overall_score` with observed task outcomes. If task_score is low/failing, "
        "avoid very high overall scores unless there is concrete evidence this node is correct and "
        "the failure is downstream-only.\n\n"
        "Return JSON only with keys: "
        "`task_independent`, `task_dependent`, `actionable_feedback`, `overall_score`.\n"
        "Each task_independent/task_dependent sub-key must be a 1-5 integer. "
        "`overall_score` must be 0-10."
    )


def _run_tep_local_critic(
    *,
    dataset: Optional[str],
    critic_model: str,
    phase: str,
    component_name: str,
    component: Any,
    prompt_value: str,
    example: Any,
    prediction: Any,
    global_score: float,
    task_specific_rubric: str,
    ground_fields: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    prompt = _build_tep_local_critic_prompt(
        dataset=dataset,
        phase=phase,
        component_name=component_name,
        component=component,
        prompt_value=prompt_value,
        example=example,
        prediction=prediction,
        global_score=global_score,
        task_specific_rubric=task_specific_rubric,
        ground_fields=ground_fields,
    )
    payload = _safe_json_object_call(prompt=prompt, model=critic_model)
    return _parse_tep_critic_result(payload)


def _build_prompt_rewrite_request(
    *,
    dataset: Optional[str],
    component_name: str,
    component_description: str,
    current_prompt: str,
    feedback: str,
    phase: str,
    beta: float,
    max_chars: int,
) -> str:
    concise_soft_cap = min(int(max_chars), 900)
    if _is_bigcodebench_dataset(dataset):
        concise_soft_cap = min(
            concise_soft_cap,
            _resolve_prompt_soft_cap(
                dataset=dataset,
                current_prompt=current_prompt,
                max_chars=max_chars,
            ),
        )
        return (
            "Rewrite this BigCodeBench component system prompt using the provided feedback.\n"
            f"Component: {component_name}\n"
            f"Description: {component_description}\n"
            f"Phase: {phase}\n"
            f"Nudging strength beta: {beta:.4f}\n\n"
            f"Current prompt:\n{current_prompt}\n\n"
            f"Actionable feedback:\n{feedback}\n\n"
            "Constraints:\n"
            "- Keep behavior-compatible unless feedback requires a change.\n"
            "- Prefer minimal, high-impact edits.\n"
            f"{_resolve_bigcodebench_rewrite_policy(component_name, phase)}"
            f"- Keep the rewritten prompt concise (target <= {concise_soft_cap} chars).\n"
            "- Return plain text JSON only.\n"
            "Output schema:\n"
            "{\n"
            '  "updated_prompt": "<rewritten prompt>",\n'
            '  "edit_summary": "<one-sentence summary>"\n'
            "}\n"
            f"The updated prompt must be <= {max_chars} characters."
        )
    return (
        "Rewrite this component system prompt using the provided feedback.\n"
        f"Component: {component_name}\n"
        f"Description: {component_description}\n"
        f"Phase: {phase}\n"
        f"Nudging strength beta: {beta:.4f}\n\n"
        f"Current prompt:\n{current_prompt}\n\n"
        f"Actionable feedback:\n{feedback}\n\n"
        "Constraints:\n"
        "- Keep behavior-compatible unless feedback requires a change.\n"
        "- Prefer minimal, high-impact edits.\n"
        "- Keep the prompt domain-specific; do NOT add unrelated requirements.\n"
        "- Do not inject extra asks about CLIs, documentation, logging, CI, or architecture "
        "unless explicitly required by feedback.\n"
        f"- Keep the rewritten prompt concise (target <= {concise_soft_cap} chars).\n"
        "- Return plain text JSON only.\n"
        "Output schema:\n"
        "{\n"
        '  "updated_prompt": "<rewritten prompt>",\n'
        '  "edit_summary": "<one-sentence summary>"\n'
        "}\n"
        f"The updated prompt must be <= {max_chars} characters."
    )


def _propose_prompt_update(
    *,
    dataset: Optional[str],
    model: str,
    component_name: str,
    component_description: str,
    current_prompt: str,
    feedback: str,
    phase: str,
    beta: float,
    max_chars: int,
    temperature: float,
) -> str:
    prompt = _build_prompt_rewrite_request(
        dataset=dataset,
        component_name=component_name,
        component_description=component_description,
        current_prompt=current_prompt,
        feedback=feedback,
        phase=phase,
        beta=beta,
        max_chars=max_chars,
    )
    payload = _safe_json_object_call(
        prompt=prompt,
        model=model,
        max_new_tokens=1400,
        temperature=temperature,
    )
    candidate = str(payload.get("updated_prompt") or "").strip()
    if not candidate:
        return current_prompt
    soft_cap = _resolve_prompt_soft_cap(
        dataset=dataset,
        current_prompt=current_prompt,
        max_chars=max_chars,
    )
    if len(candidate) > soft_cap:
        candidate = candidate[:soft_cap].rstrip()
    if len(candidate) > max_chars:
        candidate = candidate[:max_chars]
    return candidate


def _score_variance(values: Sequence[float]) -> float:
    if not values:
        return float("inf")
    vals = [float(v) for v in values if not math.isnan(float(v))]
    if not vals:
        return float("inf")
    mean_val = sum(vals) / len(vals)
    return sum((v - mean_val) ** 2 for v in vals) / len(vals)


def _metric_improved(candidate: float, baseline: float, epsilon: float = 1e-8) -> bool:
    if math.isnan(candidate):
        return False
    if math.isnan(baseline):
        return True
    return candidate > (baseline + float(epsilon))


def _proximal_prompt_gate(
    *,
    system: Any,
    prompt_var: Any,
    original_prompt: str,
    baseline_val: float,
    eval_set: Sequence[Any],
) -> Tuple[bool, float, float]:
    attempted_val = _mean_score(system, eval_set)
    if _metric_improved(attempted_val, baseline_val):
        return True, attempted_val, attempted_val
    prompt_var.set_value(original_prompt)
    return False, attempted_val, baseline_val


def _is_non_substantive_feedback(text: str) -> bool:
    feedback = str(text or "").strip().lower()
    if not feedback:
        return True
    substantive_tokens = (
        "bug",
        "logic",
        "constraint",
        "edge case",
        "incorrect",
        "accuracy",
        "retrieval",
        "evidence",
        "schema",
        "format",
        "hallucination",
        "test",
    )
    if any(token in feedback for token in substantive_tokens):
        return False
    style_tokens = (
        "style",
        "wording",
        "tone",
        "rephrase",
        "polish",
        "clarity",
        "concise",
    )
    return any(token in feedback for token in style_tokens)


def _collect_component_failure_cases(
    *,
    system: Any,
    component_name: str,
    component: Any,
    dataset: Sequence[Any],
    max_cases: int,
    ground_fields: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ex in dataset:
        score, pred = system.evaluate_one(ex, return_pred=True)
        score_val = _safe_float(score)
        comp_inputs, comp_outputs = _component_traj_snapshot(component)
        rows.append(
            {
                "score": score_val,
                "component_inputs": comp_inputs,
                "component_outputs": comp_outputs,
                "final_outputs": getattr(pred, "outputs", {}),
                "ground_truth": _select_ground_truth_fields(
                    example_dict=_example_to_dict(ex),
                    preferred_keys=ground_fields,
                ),
            }
        )
    rows.sort(key=lambda x: x.get("score", float("inf")))
    return rows[: max(0, int(max_cases))]


def _build_tep_evolution_prompt(
    *,
    dataset: Optional[str],
    component_name: str,
    component: Any,
    current_prompt: str,
    beta: float,
    population: int,
    failure_cases: Sequence[Dict[str, Any]],
) -> str:
    if _is_bigcodebench_dataset(dataset):
        return (
            "You are evolving a BigCodeBench component prompt to improve held-out pass rate.\n\n"
            f"Component: {component_name}\n"
            f"Description: {component.description}\n"
            f"Current prompt:\n{current_prompt}\n\n"
            f"Nudging strength beta: {beta:.4f}\n"
            f"Failure traces (JSON): {_json_preview(list(failure_cases), max_chars=2800)}\n\n"
            "Task: infer abstract failure categories from the traces, then generate prompt candidates.\n\n"
            "Rules:\n"
            f"- Mutate only toward benchmark-relevant abstract categories: {BIGCODEBENCH_TEP_ALLOWED_FAILURE_CATEGORIES}.\n"
            "- Do not mention example-specific domains, entities, file types, protocols, products, or literals unless they are part of the explicit task contract.\n"
            f"- Do not add unrelated boilerplate: {BIGCODEBENCH_TEP_FORBIDDEN_TOPICS}.\n"
            "- Prefer minimal edits to the incumbent prompt and preserve working constraints such as Python, `task_func`, and code-only/test-only output.\n"
            "- Each candidate should make one main change, or two tightly coupled changes at most.\n"
            "- If the traces do not justify a mutation, stay conservative.\n\n"
            "Return JSON only with key `candidates`, a list of prompt candidates.\n"
            "Generate exactly "
            f"{max(1, int(population) - 1)} candidates and include mutation_type and rationale:\n"
            "{\n"
            '  "candidates": [\n'
            '    {"prompt": "...", "mutation_type": "conservative|targeted|exploratory", "rationale": "abstract failure categories only"}\n'
            "  ]\n"
            "}"
        )
    return (
        "You are evolving prompts with a GEPA-style strategy (selection + mutation).\n"
        "Generate diverse candidate prompts that preserve strong behavior while fixing failures.\n\n"
        f"Component: {component_name}\n"
        f"Description: {component.description}\n"
        f"Current prompt:\n{current_prompt}\n\n"
        f"Nudging strength beta: {beta:.4f}\n"
        f"Failure traces (JSON): {_json_preview(list(failure_cases), max_chars=2800)}\n\n"
        "Return JSON only with key `candidates`, a list of prompt candidates.\n"
        "Generate exactly "
        f"{max(1, int(population) - 1)} candidates and include mutation_type and rationale:\n"
        "{\n"
        '  "candidates": [\n'
        '    {"prompt": "...", "mutation_type": "conservative|targeted|exploratory", "rationale": "..."}\n'
        "  ]\n"
        "}"
    )


def _propose_prompt_population(
    *,
    dataset: Optional[str],
    evolution_model: str,
    component_name: str,
    component: Any,
    current_prompt: str,
    beta: float,
    population: int,
    failure_cases: Sequence[Dict[str, Any]],
    max_chars: int,
) -> List[str]:
    prompt = _build_tep_evolution_prompt(
        dataset=dataset,
        component_name=component_name,
        component=component,
        current_prompt=current_prompt,
        beta=beta,
        population=population,
        failure_cases=failure_cases,
    )
    payload = _safe_json_object_call(
        prompt=prompt,
        model=evolution_model,
        max_new_tokens=1800,
        temperature=0.3 if _is_bigcodebench_dataset(dataset) else 0.7,
    )
    raw = payload.get("candidates") or []
    if not isinstance(raw, list):
        return []
    candidates: List[str] = []
    for item in raw:
        if isinstance(item, dict):
            text = str(item.get("prompt") or "").strip()
        else:
            text = str(item or "").strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars]
        candidates.append(text)
    uniq: List[str] = []
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        uniq.append(c)
    return uniq


def _evaluate_prompt_candidate(
    *,
    system: Any,
    prompt_var: Any,
    candidate_prompt: str,
    eval_set: Sequence[Any],
) -> float:
    original_prompt = prompt_var.value
    prompt_var.set_value(candidate_prompt)
    try:
        return _mean_score(system, eval_set)
    finally:
        prompt_var.set_value(original_prompt)


def _evolve_prompt_with_gepa(
    *,
    dataset: Optional[str],
    system: Any,
    component_name: str,
    component: Any,
    prompt_var: Any,
    evolution_model: str,
    beta: float,
    population: int,
    evolution_eval_set: Sequence[Any],
    failure_case_source: Sequence[Any],
    failure_case_budget: int,
    max_prompt_chars: int,
    ground_fields: Optional[Sequence[str]] = None,
) -> Tuple[str, float, List[Dict[str, Any]]]:
    incumbent = prompt_var.value
    incumbent_score = _mean_score(system, evolution_eval_set)
    history: List[Dict[str, Any]] = [
        {
            "candidate_type": "incumbent",
            "score": incumbent_score,
        }
    ]

    failure_cases = _collect_component_failure_cases(
        system=system,
        component_name=component_name,
        component=component,
        dataset=failure_case_source,
        max_cases=failure_case_budget,
        ground_fields=ground_fields,
    )
    proposals = _propose_prompt_population(
        dataset=dataset,
        evolution_model=evolution_model,
        component_name=component_name,
        component=component,
        current_prompt=incumbent,
        beta=beta,
        population=population,
        failure_cases=failure_cases,
        max_chars=max_prompt_chars,
    )
    best_prompt = incumbent
    best_score = incumbent_score
    for idx, proposal in enumerate(proposals, start=1):
        soft_cap = _resolve_prompt_soft_cap(
            dataset=dataset,
            current_prompt=incumbent,
            max_chars=max_prompt_chars,
        )
        if len(proposal) > soft_cap:
            proposal = proposal[:soft_cap].rstrip()
        cand_score = _evaluate_prompt_candidate(
            system=system,
            prompt_var=prompt_var,
            candidate_prompt=proposal,
            eval_set=evolution_eval_set,
        )
        history.append(
            {
                "candidate_type": f"proposal_{idx}",
                "score": cand_score,
                "chars": len(proposal),
            }
        )
        if (not math.isnan(cand_score)) and (math.isnan(best_score) or cand_score > best_score):
            best_score = cand_score
            best_prompt = proposal
    return best_prompt, best_score, history


def _compose_feedback_summary_prompt(
    *,
    prior_summary: str,
    layer_name: str,
    layer_feedback: str,
) -> str:
    return (
        "Summarize feedback for earlier pipeline layers.\n\n"
        f"Current layer: {layer_name}\n\n"
        f"Current layer feedback:\n{layer_feedback}\n\n"
        "Existing accumulated summary from deeper layers:\n"
        f"{prior_summary or '(none)'}\n\n"
        "Return a concise merged summary."
    )


def _update_feedback_summary(
    *,
    tg: Any,
    summarizer: Any,
    prior_summary: str,
    layer_name: str,
    layer_feedback: str,
    max_chars: int,
) -> str:
    clean_prior = _trim_text(prior_summary, max_chars=max_chars)
    clean_feedback = _trim_text(layer_feedback, max_chars=max(300, max_chars * 2))
    if not clean_feedback and clean_prior:
        return clean_prior
    if not clean_feedback:
        return clean_prior

    if summarizer is None:
        merged = (
            f"- Layer `{layer_name}` feedback: {clean_feedback}\n"
            f"- Prior summary: {clean_prior or '(none)'}"
        )
        return _trim_text(merged, max_chars=max_chars)

    try:
        prompt = _compose_feedback_summary_prompt(
            prior_summary=clean_prior,
            layer_name=layer_name,
            layer_feedback=clean_feedback,
        )
        input_var = tg.Variable(
            prompt,
            requires_grad=False,
            role_description="feedback summary input",
        )
        response = summarizer(input_var)
        return _trim_text(getattr(response, "value", response), max_chars=max_chars)
    except Exception:
        merged = (
            f"- Layer `{layer_name}` feedback: {clean_feedback}\n"
            f"- Prior summary: {clean_prior or '(none)'}"
        )
        return _trim_text(merged, max_chars=max_chars)


def _build_feedback_summarizer(*, tg: Any, backward_engine: Any, system_prompt: str) -> Any:
    if not str(system_prompt or "").strip():
        return None
    try:
        return tg.BlackboxLLM(engine=backward_engine, system_prompt=system_prompt)
    except Exception:
        return None


def _iter_search_configs(search_space: Dict[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    keys = list(search_space.keys())
    if not keys:
        return []
    value_lists = [list(search_space.get(k) or []) for k in keys]
    if any(len(vs) == 0 for vs in value_lists):
        return []
    return [dict(zip(keys, values)) for values in itertools.product(*value_lists)]


def _apply_component_variable_update(component: Any, values: Dict[str, Any]) -> None:
    if not values:
        return
    variable = getattr(component, "variable", None)
    if isinstance(variable, dict):
        for k, v in values.items():
            variable[k] = v
        return
    if len(values) == 1:
        component.variable = next(iter(values.values()))


def _snapshot_searchable_variables(system: Any) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    for name in system.execution_order:
        component = system.components[name]
        if getattr(component, "variable_search_space", None):
            variable = getattr(component, "variable", None)
            snap[name] = copy.deepcopy(variable)
    return snap


def _restore_searchable_variables(system: Any, snapshot: Dict[str, Any]) -> None:
    for name, variable in snapshot.items():
        if name in system.components:
            system.components[name].variable = copy.deepcopy(variable)


def _tune_searchable_components(
    *,
    system: Any,
    tune_examples: Sequence[Any],
    logger: Any,
) -> List[Dict[str, Any]]:
    tuning_history: List[Dict[str, Any]] = []
    if not tune_examples:
        return tuning_history

    for name in system.execution_order:
        component = system.components[name]
        search_space = getattr(component, "variable_search_space", None)
        if not search_space:
            continue

        configs = _iter_search_configs(search_space)
        if not configs:
            continue

        base_variable = copy.deepcopy(getattr(component, "variable", None))
        best_config = None
        best_score = float("nan")

        logger.info(
            "Hyperparameter search on component `%s` over %d configs.",
            name,
            len(configs),
        )

        for cfg_idx, config in enumerate(configs, start=1):
            _apply_component_variable_update(component, config)
            try:
                score = _mean_score(system, tune_examples)
            except Exception as err:
                logger.warning(
                    "Config failed for `%s` (%s): %s",
                    name,
                    json.dumps(config, sort_keys=True),
                    err,
                )
                score = float("nan")

            tuning_history.append(
                {
                    "component": name,
                    "config_index": cfg_idx,
                    "config": dict(config),
                    "score": score,
                }
            )
            logger.info(
                "Search `%s` %d/%d | config=%s | score=%.6f",
                name,
                cfg_idx,
                len(configs),
                json.dumps(config, sort_keys=True),
                score,
            )
            if not math.isnan(score) and (math.isnan(best_score) or score >= best_score):
                best_score = score
                best_config = dict(config)

        component.variable = copy.deepcopy(base_variable)
        if best_config is not None:
            _apply_component_variable_update(component, best_config)
            logger.info(
                "Selected config for `%s`: %s (score=%.6f)",
                name,
                json.dumps(best_config, sort_keys=True),
                best_score,
            )
        else:
            logger.warning(
                "No valid config found for `%s`; keeping default variable.",
                name,
            )

    return tuning_history


def _collect_trainable_components(system: Any, tg: Any) -> List[Tuple[str, Any, Any]]:
    return _shared_collect_trainable_components(system, tg=tg)


def _collect_sink_trainable_components(
    trainable_components: Sequence[Tuple[str, Any, Any]]
) -> List[Tuple[str, Any, Any]]:
    sinks: List[Tuple[str, Any, Any]] = []
    for idx, entry in enumerate(trainable_components):
        _name, component, _prompt_var = entry
        output_fields = set(component.output_fields or [])
        consumed_by_later_trainable = False
        for down_idx in range(idx + 1, len(trainable_components)):
            _down_name, down_component, _down_prompt_var = trainable_components[down_idx]
            if output_fields.intersection(set(down_component.input_fields or [])):
                consumed_by_later_trainable = True
                break
        if not consumed_by_later_trainable:
            sinks.append(entry)
    return sinks


def _run_tep_free_phase(
    *,
    dataset: Optional[str],
    system: Any,
    trainable_components: Sequence[Tuple[str, Any, Any]],
    train_pool: Sequence[Any],
    rng: random.Random,
    critic_model: str,
    task_specific_rubric: str,
    free_iters: int,
    free_window: int,
    free_var_epsilon: float,
    free_target_score: float,
    temp_min: float,
    temp_max: float,
    max_prompt_chars: int,
    proximal_prompt_edit: bool,
    proximal_eval_set: Sequence[Any],
    ground_fields: Optional[Sequence[str]],
    logger: Any,
) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    if not train_pool:
        return history

    safe_window = max(1, int(free_window))
    iters = max(0, int(free_iters))
    t_min = float(min(temp_min, temp_max))
    t_max = float(max(temp_min, temp_max))

    for comp_idx, (component_name, component, prompt_var) in enumerate(trainable_components, start=1):
        logger.info(
            "TEP free phase component %d/%d `%s`.",
            comp_idx,
            len(trainable_components),
            component_name,
        )
        score_window: List[float] = []
        current_val_mean = (
            _mean_score(system, proximal_eval_set)
            if proximal_prompt_edit and proximal_eval_set
            else float("nan")
        )
        for local_iter in range(1, iters + 1):
            ex = train_pool[rng.randrange(len(train_pool))]
            task_score, pred = system.evaluate_one(ex, return_pred=True)
            task_score_val = _safe_float(task_score)

            critic_free = _run_tep_local_critic(
                dataset=dataset,
                critic_model=critic_model,
                phase="free",
                component_name=component_name,
                component=component,
                prompt_value=prompt_var.value,
                example=ex,
                prediction=pred,
                global_score=task_score_val,
                task_specific_rubric=task_specific_rubric,
                ground_fields=ground_fields,
            )
            free_local_score = float(critic_free["overall_score"])
            feedback = str(critic_free.get("actionable_feedback") or "").strip()

            sampled_temp = rng.uniform(t_min, t_max)
            candidate_prompt = _propose_prompt_update(
                dataset=dataset,
                model=critic_model,
                component_name=component_name,
                component_description=str(component.description or ""),
                current_prompt=prompt_var.value,
                feedback=feedback,
                phase="free",
                beta=0.0,
                max_chars=max_prompt_chars,
                temperature=sampled_temp,
            )

            accepted = False
            selected_local_score = free_local_score
            selected_task_score = task_score_val
            attempted_val_mean = float("nan")
            effective_val_mean = current_val_mean
            rejection_reason = ""
            if candidate_prompt and candidate_prompt != prompt_var.value:
                original_prompt = prompt_var.value
                prompt_var.set_value(candidate_prompt)
                cand_task_score, cand_pred = system.evaluate_one(ex, return_pred=True)
                cand_task_score_val = _safe_float(cand_task_score)
                critic_candidate = _run_tep_local_critic(
                    dataset=dataset,
                    critic_model=critic_model,
                    phase="free",
                    component_name=component_name,
                    component=component,
                    prompt_value=prompt_var.value,
                    example=ex,
                    prediction=cand_pred,
                    global_score=cand_task_score_val,
                    task_specific_rubric=task_specific_rubric,
                    ground_fields=ground_fields,
                )
                cand_local_score = float(critic_candidate["overall_score"])
                if (
                    cand_local_score + 1e-8 >= free_local_score
                    and (
                        math.isnan(cand_task_score_val)
                        or math.isnan(task_score_val)
                        or cand_task_score_val + 1e-8 >= task_score_val
                    )
                ):
                    if proximal_prompt_edit and proximal_eval_set:
                        accepted, attempted_val_mean, effective_val_mean = _proximal_prompt_gate(
                            system=system,
                            prompt_var=prompt_var,
                            original_prompt=original_prompt,
                            baseline_val=current_val_mean,
                            eval_set=proximal_eval_set,
                        )
                        if accepted:
                            current_val_mean = effective_val_mean
                            selected_local_score = cand_local_score
                            selected_task_score = cand_task_score_val
                            feedback = str(critic_candidate.get("actionable_feedback") or feedback)
                        else:
                            rejection_reason = "proximal_val"
                    else:
                        accepted = True
                        selected_local_score = cand_local_score
                        selected_task_score = cand_task_score_val
                        feedback = str(critic_candidate.get("actionable_feedback") or feedback)
                else:
                    rejection_reason = "local_or_task"
                    prompt_var.set_value(original_prompt)

            score_window.append(selected_local_score)
            window_scores = score_window[-safe_window:]
            window_variance = _score_variance(window_scores)
            converged_by_variance = len(score_window) >= safe_window and (
                window_variance <= float(free_var_epsilon)
            )
            converged_by_non_substantive = (
                selected_local_score >= float(free_target_score)
                and (not math.isnan(selected_task_score))
                and selected_task_score >= 0.5
                and _is_non_substantive_feedback(feedback)
            )
            converged = bool(converged_by_variance or converged_by_non_substantive)

            history.append(
                {
                    "phase": "tep_free",
                    "component": component_name,
                    "component_index": comp_idx,
                    "iter": local_iter,
                    "local_score": selected_local_score,
                    "task_score": selected_task_score,
                    "accepted": accepted,
                    "temperature": sampled_temp,
                    "score_variance_window": window_variance,
                    "converged": converged,
                    "proximal_attempt_val": attempted_val_mean,
                    "proximal_effective_val": effective_val_mean,
                    "rejection_reason": rejection_reason,
                    "feedback_preview": _trim_text(feedback, max_chars=220),
                }
            )
            logger.info(
                "TEP free `%s` iter %d/%d | local=%.3f | task=%.3f | variance=%.3f | accepted=%s | prox_val=%s%s%s%s",
                component_name,
                local_iter,
                iters,
                selected_local_score,
                selected_task_score,
                window_variance,
                str(accepted).lower(),
                (
                    f"{effective_val_mean:.6f}"
                    if proximal_prompt_edit and not math.isnan(effective_val_mean)
                    else "skip"
                ),
                (
                    f" | attempted_val={attempted_val_mean:.6f}"
                    if proximal_prompt_edit and not math.isnan(attempted_val_mean)
                    else ""
                ),
                f" | reject={rejection_reason}" if rejection_reason else "",
                " | converged" if converged else "",
            )
            if converged:
                break
    return history


def _run_tep_parallel_free_phase_bigcodebench(
    *,
    dataset: Optional[str],
    system: Any,
    trainable_components: Sequence[Tuple[str, Any, Any]],
    train_pool: Sequence[Any],
    rng: random.Random,
    critic_model: str,
    task_specific_rubric: str,
    free_iters: int,
    temp_min: float,
    temp_max: float,
    max_prompt_chars: int,
    proximal_prompt_edit: bool,
    proximal_eval_set: Sequence[Any],
    ground_fields: Optional[Sequence[str]],
    logger: Any,
) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    if not train_pool:
        return history

    iters = max(0, int(free_iters))
    if iters <= 0:
        return history

    t_min = float(min(temp_min, temp_max))
    t_max = float(max(temp_min, temp_max))
    current_val_mean = (
        _mean_score(system, proximal_eval_set)
        if proximal_prompt_edit and proximal_eval_set
        else float("nan")
    )

    for local_iter in range(1, iters + 1):
        baseline_prompts = _snapshot_prompts(trainable_components)
        logger.info(
            "TEP free phase parallel round %d/%d | baseline val=%s",
            local_iter,
            iters,
            f"{current_val_mean:.6f}" if not math.isnan(current_val_mean) else "skip",
        )

        sampled_examples = _sample_subset(
            train_pool,
            rng,
            min(len(trainable_components), len(train_pool)),
        )
        while len(sampled_examples) < len(trainable_components):
            sampled_examples.append(train_pool[rng.randrange(len(train_pool))])

        component_records: List[Dict[str, Any]] = []
        proposal_requests: List[Dict[str, Any]] = []

        for comp_idx, ((component_name, component, prompt_var), ex) in enumerate(
            zip(trainable_components, sampled_examples),
            start=1,
        ):
            _restore_prompts(trainable_components, baseline_prompts)
            task_score, pred = system.evaluate_one(ex, return_pred=True)
            task_score_val = _safe_float(task_score)
            critic_free = _run_tep_local_critic(
                dataset=dataset,
                critic_model=critic_model,
                phase="free",
                component_name=component_name,
                component=component,
                prompt_value=prompt_var.value,
                example=ex,
                prediction=pred,
                global_score=task_score_val,
                task_specific_rubric=task_specific_rubric,
                ground_fields=ground_fields,
            )
            sampled_temp = rng.uniform(t_min, t_max)
            feedback = str(critic_free.get("actionable_feedback") or "").strip()
            record = {
                "component": component_name,
                "component_index": comp_idx,
                "component_obj": component,
                "prompt_var": prompt_var,
                "example": ex,
                "current_prompt": baseline_prompts[component_name],
                "feedback": feedback,
                "temperature": sampled_temp,
                "local_score": float(critic_free["overall_score"]),
                "task_score": task_score_val,
                "candidate_local_score": float("nan"),
                "candidate_task_score": float("nan"),
                "candidate_prompt": baseline_prompts[component_name],
                "accepted": False,
                "rejection_reason": "",
            }
            component_records.append(record)
            proposal_requests.append(
                {
                    "component_name": component_name,
                    "component_description": str(component.description or ""),
                    "current_prompt": baseline_prompts[component_name],
                    "feedback": feedback,
                    "phase": "free",
                    "beta": 0.0,
                    "max_chars": max_prompt_chars,
                    "temperature": sampled_temp,
                }
            )

        proposed_map = _parallel_propose_prompt_updates(
            dataset=dataset,
            model=critic_model,
            requests=proposal_requests,
        )

        candidate_updates: Dict[str, str] = {}
        for record in component_records:
            component_name = str(record["component"])
            prompt_var = record["prompt_var"]
            component = record["component_obj"]
            candidate_prompt = str(proposed_map.get(component_name, record["current_prompt"]) or "")
            record["candidate_prompt"] = candidate_prompt
            if not candidate_prompt or candidate_prompt == record["current_prompt"]:
                record["rejection_reason"] = "no_change"
                continue

            _restore_prompts(trainable_components, baseline_prompts)
            prompt_var.set_value(candidate_prompt)
            cand_task_score, cand_pred = system.evaluate_one(record["example"], return_pred=True)
            cand_task_score_val = _safe_float(cand_task_score)
            critic_candidate = _run_tep_local_critic(
                dataset=dataset,
                critic_model=critic_model,
                phase="free",
                component_name=component_name,
                component=component,
                prompt_value=prompt_var.value,
                example=record["example"],
                prediction=cand_pred,
                global_score=cand_task_score_val,
                task_specific_rubric=task_specific_rubric,
                ground_fields=ground_fields,
            )
            cand_local_score = float(critic_candidate["overall_score"])
            record["candidate_local_score"] = cand_local_score
            record["candidate_task_score"] = cand_task_score_val
            if (
                cand_local_score + 1e-8 >= float(record["local_score"])
                and (
                    math.isnan(cand_task_score_val)
                    or math.isnan(float(record["task_score"]))
                    or cand_task_score_val + 1e-8 >= float(record["task_score"])
                )
            ):
                candidate_updates[component_name] = candidate_prompt
            else:
                record["rejection_reason"] = "local_or_task"

        accepted_subset: List[str] = []
        subset_score = current_val_mean
        subset_history: List[Dict[str, Any]] = []
        if candidate_updates:
            if proximal_prompt_edit and proximal_eval_set:
                best_prompts, best_score, accepted_subset, subset_history = _select_best_prompt_update_subset(
                    system=system,
                    trainable_components=trainable_components,
                    baseline_prompts=baseline_prompts,
                    baseline_score=current_val_mean,
                    candidate_updates=candidate_updates,
                    eval_set=proximal_eval_set,
                )
                if accepted_subset and _metric_improved(best_score, current_val_mean):
                    _restore_prompts(trainable_components, best_prompts)
                    current_val_mean = best_score
                    subset_score = best_score
                else:
                    _restore_prompts(trainable_components, baseline_prompts)
                    accepted_subset = []
            else:
                merged_prompts = dict(baseline_prompts)
                merged_prompts.update(candidate_updates)
                _restore_prompts(trainable_components, merged_prompts)
                accepted_subset = list(candidate_updates.keys())
                subset_score = float("nan")
        else:
            _restore_prompts(trainable_components, baseline_prompts)

        if subset_history:
            logger.info(
                "TEP free parallel round %d combo search | best_subset=%s | best_val=%s",
                local_iter,
                ",".join(accepted_subset) if accepted_subset else "(none)",
                f"{subset_score:.6f}" if not math.isnan(subset_score) else "skip",
            )

        accepted_set = set(accepted_subset)
        for record in component_records:
            component_name = str(record["component"])
            accepted = component_name in accepted_set
            rejection_reason = str(record["rejection_reason"] or "")
            if (
                not accepted
                and not rejection_reason
                and component_name in candidate_updates
                and proximal_prompt_edit
            ):
                rejection_reason = "proximal_val"

            history.append(
                {
                    "phase": "tep_free_parallel",
                    "component": component_name,
                    "component_index": record["component_index"],
                    "iter": local_iter,
                    "local_score": record["local_score"],
                    "task_score": record["task_score"],
                    "accepted": accepted,
                    "temperature": record["temperature"],
                    "score_variance_window": 0.0,
                    "converged": False,
                    "proximal_attempt_val": subset_score if component_name in candidate_updates else float("nan"),
                    "proximal_effective_val": current_val_mean,
                    "rejection_reason": rejection_reason,
                    "feedback_preview": _trim_text(str(record["feedback"]), max_chars=220),
                    "candidate_local_score": record["candidate_local_score"],
                    "candidate_task_score": record["candidate_task_score"],
                    "candidate_subset_selected": accepted,
                }
            )
            logger.info(
                "TEP free parallel `%s` iter %d/%d | local=%.3f | task=%.3f | accepted=%s | prox_val=%s%s%s",
                component_name,
                local_iter,
                iters,
                float(record["local_score"]),
                float(record["task_score"]),
                str(accepted).lower(),
                (
                    f"{current_val_mean:.6f}"
                    if proximal_prompt_edit and not math.isnan(current_val_mean)
                    else "skip"
                ),
                (
                    f" | attempted_val={subset_score:.6f}"
                    if proximal_prompt_edit and component_name in candidate_updates and not math.isnan(subset_score)
                    else ""
                ),
                f" | reject={rejection_reason}" if rejection_reason else "",
            )

    return history


def _run_textgrad_updates(
    *,
    tg: Any,
    backward_engine: Any,
    optimizer: Any,
    system: Any,
    step_examples: Sequence[Any],
    target_trainables: Sequence[Tuple[str, Any, Any]],
    feedback_mode: str = "standard",
    feedback_summarizer: Any = None,
    feedback_summary_max_chars: int = 1200,
) -> Tuple[float, int]:
    step_scores: List[float] = []
    updates_applied = 0

    for ex in step_examples:
        optimizer.zero_grad()
        score, pred = system.evaluate_one(ex, return_pred=True)
        score_val = _safe_float(score)
        if not math.isnan(score_val):
            step_scores.append(score_val)

        if feedback_mode == "summarization":
            trainables_for_feedback = list(reversed(list(target_trainables)))
            prior_feedback_summary = ""
        else:
            trainables_for_feedback = list(target_trainables)
            prior_feedback_summary = ""

        for name, component, prompt_var in trainables_for_feedback:
            output_var = getattr(component, "last_output_variable", None)
            if output_var is None:
                continue

            feedback_instruction = _build_terminal_feedback_instruction(
                component_name=name,
                component=component,
                prompt_value=prompt_var.value,
                example=ex,
                score=score_val,
                prediction=pred,
                ground_fields=system.ground_fields,
                prior_layer_feedback_summary=prior_feedback_summary,
            )
            loss_fn = tg.TextLoss(feedback_instruction, engine=backward_engine)
            loss = loss_fn(output_var)
            feedback_text = _trim_text(getattr(loss, "value", ""), max_chars=4000)
            loss.backward(engine=backward_engine)

            if feedback_mode == "summarization":
                prior_feedback_summary = _update_feedback_summary(
                    tg=tg,
                    summarizer=feedback_summarizer,
                    prior_summary=prior_feedback_summary,
                    layer_name=name,
                    layer_feedback=feedback_text,
                    max_chars=feedback_summary_max_chars,
                )

        has_any_gradient = any(bool(prompt_var.gradients) for _, _, prompt_var in target_trainables)
        if not has_any_gradient:
            continue

        optimizer.step()
        updates_applied += 1

    train_mean = sum(step_scores) / len(step_scores) if step_scores else float("nan")
    return train_mean, updates_applied


def _format_joint_evolution_summary(component_updates: Sequence[Dict[str, Any]]) -> str:
    if not component_updates:
        return "none"
    return ",".join(
        f"{item['component']}:{'applied' if item.get('evolution_applied') else 'kept'}"
        for item in component_updates
    )


def _run_tep_joint_nudged_phase(
    *,
    dataset: Optional[str],
    tg: Any,
    backward_engine: Any,
    critic_model: str,
    system: Any,
    trainable_components: Sequence[Tuple[str, Any, Any]],
    train_pool: Sequence[Any],
    val_eval_set: Sequence[Any],
    rng: random.Random,
    train_steps: int,
    train_examples_per_step: int,
    val_check_interval: int,
    feedback_mode: str,
    feedback_summarizer: Any,
    feedback_summary_max_chars: int,
    nudged_beta: float,
    nudged_beta_decay: float,
    evolution_val_size: int,
    evolution_population: int,
    evolution_case_budget: int,
    prompt_max_chars: int,
    proximal_prompt_edit: bool,
    logger: Any,
    checkpoint_writer: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict[str, Any]], float, Dict[str, str]]:
    history: List[Dict[str, Any]] = []
    optimizer = tg.TGD(
        parameters=[prompt_var for _, _, prompt_var in trainable_components],
        engine=backward_engine,
    )
    joint_best_val = _mean_score(system, val_eval_set)
    joint_current_val = joint_best_val
    joint_best_prompts = _snapshot_prompts(trainable_components)
    logger.info(
        "TEP joint nudged phase (BigCodeBench) | components=%s | baseline val_mean=%.6f",
        ", ".join(name for name, _, _ in trainable_components),
        joint_best_val,
    )

    for step in range(1, max(0, int(train_steps)) + 1):
        beta = float(nudged_beta) * (float(nudged_beta_decay) ** max(0, step - 1))
        step_start_prompts = _snapshot_prompts(trainable_components)
        step_start_val = joint_current_val
        step_examples = _sample_subset(
            train_pool,
            rng,
            min(int(train_examples_per_step), len(train_pool)),
        )
        train_mean, updates_applied = _run_textgrad_updates(
            tg=tg,
            backward_engine=backward_engine,
            optimizer=optimizer,
            system=system,
            step_examples=step_examples,
            target_trainables=trainable_components,
            feedback_mode=feedback_mode,
            feedback_summarizer=feedback_summarizer,
            feedback_summary_max_chars=int(feedback_summary_max_chars),
        )

        textgrad_attempted_val_mean = float("nan")
        textgrad_proximal_decision = "disabled"
        post_textgrad_val = step_start_val
        prompts_changed_after_tg = _snapshot_prompts(trainable_components) != step_start_prompts
        if bool(proximal_prompt_edit):
            if prompts_changed_after_tg:
                textgrad_attempted_val_mean = _mean_score(system, val_eval_set)
                if _metric_improved(textgrad_attempted_val_mean, step_start_val):
                    textgrad_proximal_decision = "accepted"
                    post_textgrad_val = textgrad_attempted_val_mean
                else:
                    _restore_prompts(trainable_components, step_start_prompts)
                    textgrad_proximal_decision = "reverted"
                    post_textgrad_val = step_start_val
            else:
                textgrad_attempted_val_mean = step_start_val
                textgrad_proximal_decision = "unchanged"
                post_textgrad_val = step_start_val

        post_textgrad_prompts = _snapshot_prompts(trainable_components)
        evo_eval_size = min(int(evolution_val_size), len(val_eval_set))
        evo_eval_set = _sample_subset(val_eval_set, rng, evo_eval_size)
        if not evo_eval_set:
            evo_eval_set = list(val_eval_set)
        failure_source = step_examples if step_examples else evo_eval_set
        incumbent_evo_score = _evaluate_prompt_state(
            system=system,
            trainable_components=trainable_components,
            prompt_values=post_textgrad_prompts,
            eval_set=evo_eval_set,
        )
        proposal_requests: List[Dict[str, Any]] = []
        component_updates: List[Dict[str, Any]] = []
        for component_name, component, _prompt_var in trainable_components:
            failure_cases = _collect_component_failure_cases(
                system=system,
                component_name=component_name,
                component=component,
                dataset=failure_source,
                max_cases=max(0, int(evolution_case_budget)),
                ground_fields=list(system.ground_fields or []),
            )
            proposal_requests.append(
                {
                    "component_name": component_name,
                    "component": component,
                    "current_prompt": post_textgrad_prompts[component_name],
                    "beta": beta,
                    "population": max(1, int(evolution_population)),
                    "failure_cases": failure_cases,
                    "max_chars": max(200, int(prompt_max_chars)),
                }
            )
        proposal_map = _parallel_propose_prompt_populations(
            dataset=dataset,
            evolution_model=critic_model,
            requests=proposal_requests,
        )

        gepa_candidate_updates: Dict[str, str] = {}
        for component_name, component, _prompt_var in trainable_components:
            evo_history: List[Dict[str, Any]] = [
                {
                    "candidate_type": "incumbent",
                    "score": incumbent_evo_score,
                }
            ]
            best_candidate_prompt = ""
            best_candidate_score = float("nan")
            for idx, proposal in enumerate(proposal_map.get(component_name, []), start=1):
                candidate_state = dict(post_textgrad_prompts)
                candidate_state[component_name] = proposal
                cand_score = _evaluate_prompt_state(
                    system=system,
                    trainable_components=trainable_components,
                    prompt_values=candidate_state,
                    eval_set=evo_eval_set,
                )
                evo_history.append(
                    {
                        "candidate_type": f"proposal_{idx}",
                        "score": cand_score,
                        "chars": len(proposal),
                    }
                )
                if (
                    proposal != post_textgrad_prompts[component_name]
                    and (
                        not best_candidate_prompt
                        or _metric_improved(cand_score, best_candidate_score)
                    )
                ):
                    best_candidate_prompt = proposal
                    best_candidate_score = cand_score

            if best_candidate_prompt:
                gepa_candidate_updates[component_name] = best_candidate_prompt
            component_updates.append(
                {
                    "component": component_name,
                    "evolution_applied": False,
                    "evolution_best_score": best_candidate_score,
                    "evolution_incumbent_score": incumbent_evo_score,
                    "evolution_candidates": evo_history,
                }
            )

        accepted_subset: List[str] = []
        evolution_candidate_applied = False
        evolution_subset_history: List[Dict[str, Any]] = []
        if gepa_candidate_updates:
            best_joint_prompts, best_joint_score, accepted_subset, evolution_subset_history = (
                _select_best_prompt_update_subset(
                    system=system,
                    trainable_components=trainable_components,
                    baseline_prompts=post_textgrad_prompts,
                    baseline_score=incumbent_evo_score,
                    candidate_updates=gepa_candidate_updates,
                    eval_set=evo_eval_set,
                )
            )
            if accepted_subset and _metric_improved(best_joint_score, incumbent_evo_score):
                _restore_prompts(trainable_components, best_joint_prompts)
                evolution_candidate_applied = True
            else:
                _restore_prompts(trainable_components, post_textgrad_prompts)
                accepted_subset = []
        else:
            _restore_prompts(trainable_components, post_textgrad_prompts)

        accepted_subset_set = set(accepted_subset)
        for item in component_updates:
            item["evolution_applied"] = item["component"] in accepted_subset_set

        should_val = bool(proximal_prompt_edit) or (
            (step % max(1, int(val_check_interval)) == 0) or (step == int(train_steps))
        )
        gepa_attempted_val_mean = float("nan")
        gepa_proximal_decision = "disabled"
        val_mean = float("nan")
        if bool(proximal_prompt_edit):
            if _snapshot_prompts(trainable_components) != post_textgrad_prompts:
                gepa_attempted_val_mean = _mean_score(system, val_eval_set)
                if _metric_improved(gepa_attempted_val_mean, post_textgrad_val):
                    gepa_proximal_decision = "accepted"
                    val_mean = gepa_attempted_val_mean
                else:
                    _restore_prompts(trainable_components, post_textgrad_prompts)
                    gepa_proximal_decision = "reverted"
                    val_mean = post_textgrad_val
            else:
                gepa_attempted_val_mean = post_textgrad_val
                gepa_proximal_decision = "unchanged"
                val_mean = post_textgrad_val
        elif should_val:
            gepa_attempted_val_mean = _mean_score(system, val_eval_set)
            val_mean = gepa_attempted_val_mean

        if not math.isnan(val_mean):
            joint_current_val = val_mean

        history.append(
            {
                "phase": "tep_nudged_joint",
                "step": step,
                "beta": beta,
                "train_mean": train_mean,
                "val_mean": val_mean,
                "train_examples_used": len(step_examples),
                "updates_applied": updates_applied,
                "target_components": [name for name, _, _ in trainable_components],
                "component_updates": component_updates,
                "textgrad_attempted_val_mean": textgrad_attempted_val_mean,
                "textgrad_proximal_decision": textgrad_proximal_decision,
                "gepa_attempted_val_mean": gepa_attempted_val_mean,
                "gepa_proximal_decision": gepa_proximal_decision,
                "proximal_baseline_val_mean": step_start_val,
                "post_textgrad_val_mean": post_textgrad_val,
                "evolution_candidate_applied": evolution_candidate_applied,
                "evolution_subset_history": evolution_subset_history,
            }
        )
        logger.info(
            "TEP joint step %d/%d | beta=%.4f | train=%.6f | val=%s | updates=%d/%d | tg_prox=%s%s | evo=%s | gepa_prox=%s%s",
            step,
            train_steps,
            beta,
            train_mean,
            f"{val_mean:.6f}" if not math.isnan(val_mean) else "skip",
            updates_applied,
            len(step_examples),
            textgrad_proximal_decision,
            (
                f"({textgrad_attempted_val_mean:.6f})"
                if bool(proximal_prompt_edit)
                and not math.isnan(textgrad_attempted_val_mean)
                and abs(textgrad_attempted_val_mean - step_start_val) > 1e-8
                else ""
            ),
            _format_joint_evolution_summary(component_updates),
            gepa_proximal_decision,
            (
                f"({gepa_attempted_val_mean:.6f})"
                if bool(proximal_prompt_edit)
                and not math.isnan(gepa_attempted_val_mean)
                and (math.isnan(val_mean) or abs(gepa_attempted_val_mean - val_mean) > 1e-8)
                else ""
            ),
        )

        if (not math.isnan(val_mean)) and _metric_improved(val_mean, joint_best_val):
            joint_best_val = val_mean
            joint_best_prompts = _snapshot_prompts(trainable_components)
            logger.info("TEP joint new global best val mean: %.6f", joint_best_val)
        if checkpoint_writer is not None:
            checkpoint_writer(f"tep_joint_step_{step}")

    return history, joint_best_val, joint_best_prompts


def main():
    args = _parse_args()
    args = _apply_bigcodebench_tep_run_defaults(args)
    load_dotenv(args.dotenv_path)

    if args.final_val_eval_size is not None and int(args.final_val_eval_size) <= 0:
        raise ValueError("--final_val_eval_size must be a positive integer when provided.")
    if args.final_split_eval_size is not None and int(args.final_split_eval_size) <= 0:
        raise ValueError("--final_split_eval_size must be a positive integer when provided.")

    bigcodebench_uncapped_default = False
    if (
        args.dataset == "bigcodebench"
        and args.llm_max_tokens is None
        and os.getenv("TEP_LLM_MAX_TOKENS") is not None
    ):
        os.environ.pop("TEP_LLM_MAX_TOKENS", None)
        bigcodebench_uncapped_default = True

    if args.llm_max_tokens is not None:
        if args.llm_max_tokens <= 0:
            raise ValueError("--llm_max_tokens must be a positive integer.")
        os.environ["TEP_LLM_MAX_TOKENS"] = str(int(args.llm_max_tokens))

    workflow_name = str(args.workflow_name or args.dataset)
    run_dir = osp.join(args.output_dir, args.dataset, workflow_name, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    logger = setup_logger(__name__, log_file=osp.join(run_dir, "output.log"))
    logger.info("Starting TEP training.")
    logger.info("Args: %s", json.dumps(vars(args), indent=2, sort_keys=True))
    logger.info(
        "LiteLLM max tokens per call: %s",
        os.getenv("TEP_LLM_MAX_TOKENS") or "unset (provider default)",
    )
    if bigcodebench_uncapped_default:
        logger.info("Cleared TEP_LLM_MAX_TOKENS for BigCodeBench default uncapped execution.")
    if (
        args.dataset == "bigcodebench"
        and args.system_state_dict_path == str(BIGCODEBENCH_DEFAULT_PROMPT_STATE_PATH)
    ):
        logger.info(
            "Using default BigCodeBench prompt snapshot: %s",
            args.system_state_dict_path,
        )
    if (
        args.dataset == "bigcodebench"
        and args.split_manifest == str(BIGCODEBENCH_DEFAULT_SPLIT_MANIFEST_PATH)
    ):
        logger.info(
            "Using default BigCodeBench split manifest: %s",
            args.split_manifest,
        )

    tg = _ensure_textgrad_importable()

    backward_model = (
        args.backward_model
        or os.getenv("OPENROUTER_DEFAULT_MODEL")
        or "openrouter/openai/gpt-4o"
    )
    backward_engine = tg.get_engine(f"experimental:{backward_model}", cache=False)
    logger.info("Backward/optimizer model: %s", backward_model)

    feedback_mode = str(args.feedback_mode or "standard")
    if feedback_mode == "summarization":
        summary_prompt = str(args.feedback_summary_system_prompt or "").strip()
        summary_suffix = str(args.feedback_summary_suffix or "").strip()
        if summary_suffix and summary_suffix not in summary_prompt:
            spacer = "" if not summary_prompt or summary_prompt.endswith((" ", "\n")) else " "
            summary_prompt = f"{summary_prompt}{spacer}{summary_suffix}".strip()
        feedback_summarizer = _build_feedback_summarizer(
            tg=tg,
            backward_engine=backward_engine,
            system_prompt=summary_prompt,
        )
        logger.info(
            "Feedback mode: summarization | summary_prompt=%s",
            summary_prompt,
        )
    else:
        feedback_summarizer = None
        logger.info("Feedback mode: standard")

    system = registered_workflows[workflow_name](
        log_dir=run_dir,
        max_sample_workers=args.max_sample_workers,
        max_eval_workers=args.max_eval_workers,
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

    if not trainset:
        raise ValueError("Train set is empty; cannot run TextGrad training.")
    if not valset:
        raise ValueError("Validation set is empty; cannot select best prompt.")

    rng = random.Random(args.seed if args.seed is not None else 0)
    train_pool = _sample_subset(
        rows=trainset,
        rng=rng,
        n=args.max_train_examples if args.max_train_examples is not None else len(trainset),
    )
    val_eval_set = _sample_subset(
        rows=valset,
        rng=rng,
        n=args.val_eval_size if args.val_eval_size is not None else len(valset),
    )

    trainable_components = _collect_trainable_components(system, tg)
    if not trainable_components:
        raise ValueError(
            f"No prompt-trainable components found in workflow `{workflow_name}`."
        )
    logger.info(
        "Trainable components: %s",
        ", ".join(name for name, _, _ in trainable_components),
    )

    sink_trainables = _collect_sink_trainable_components(trainable_components)
    logger.info(
        "Terminal trainable components: %s",
        ", ".join(name for name, _, _ in sink_trainables),
    )

    if args.system_state_dict_path:
        loaded_prompt_values = _load_prompt_state_dict(args.system_state_dict_path)
        _restore_prompts(trainable_components, loaded_prompt_values)
        trainable_names = {name for name, _, _ in trainable_components}
        matched = sorted(name for name in loaded_prompt_values if name in trainable_names)
        missing = sorted(name for name in trainable_names if name not in loaded_prompt_values)
        extra = sorted(name for name in loaded_prompt_values if name not in trainable_names)
        logger.info(
            "Loaded prompt state from %s | matched=%d | missing=%s | extra=%s",
            args.system_state_dict_path,
            len(matched),
            ",".join(missing) if missing else "(none)",
            ",".join(extra) if extra else "(none)",
        )

    tune_history: List[Dict[str, Any]] = []
    searchable_snapshot_before = _snapshot_searchable_variables(system)
    if args.tune_searchable_components:
        tune_examples = _sample_subset(
            rows=train_pool,
            rng=rng,
            n=args.hyperparam_search_size if args.hyperparam_search_size is not None else len(train_pool),
        )
        logger.info(
            "Running global hyperparameter search on %d example(s).",
            len(tune_examples),
        )
        tune_history = _tune_searchable_components(
            system=system,
            tune_examples=tune_examples,
            logger=logger,
        )
    else:
        logger.info("Skipping global hyperparameter search.")
    searchable_snapshot_after = _snapshot_searchable_variables(system)

    baseline_val = _mean_score(system, val_eval_set)
    best_val = baseline_val
    best_prompts = _snapshot_prompts(trainable_components)
    history: List[Dict[str, Any]] = [
        {
            "step": 0,
            "val_mean": baseline_val,
            "train_examples_used": 0,
            "updates_applied": 0,
            "optimization_mode": args.optimization_mode,
            "feedback_mode": feedback_mode,
        }
    ]
    logger.info("Baseline val mean: %.6f", baseline_val)

    def persist_progress(status: str, note: str = "") -> None:
        _write_training_progress(
            run_dir=run_dir,
            history=history,
            best_prompts=best_prompts,
            best_val=best_val,
            tune_history=tune_history,
            searchable_snapshot_before=searchable_snapshot_before,
            searchable_snapshot_after=searchable_snapshot_after,
            status=status,
            note=note,
        )

    persist_progress("running", "baseline_ready")

    train_examples_per_step = args.train_examples_per_step
    if train_examples_per_step is None or train_examples_per_step <= 0:
        train_examples_per_step = len(train_pool)
    val_check_interval = max(1, int(args.val_check_interval))
    task_specific_rubric = str(args.tep_task_specific_rubric or TEP_TASK_DEPENDENT_DEFAULT_RUBRIC)
    if (
        str(args.dataset or "").strip().lower() == "bigcodebench"
        and task_specific_rubric.strip() == TEP_TASK_DEPENDENT_DEFAULT_RUBRIC.strip()
    ):
        task_specific_rubric = TEP_TASK_DEPENDENT_BIGCODEBENCH_RUBRIC
        logger.info("Using dataset-specific TEP rubric for BigCodeBench.")

    if args.optimization_mode == "tep":
        critic_model = str(args.tep_critic_model or backward_model)
        logger.info(
            "Optimization mode: tep (%d trainable component(s)). critic_model=%s | proximal_prompt_edit=%s",
            len(trainable_components),
            critic_model,
            str(bool(args.proximal_prompt_edit)).lower(),
        )
        if _is_bigcodebench_dataset(args.dataset):
            logger.info(
                "Using BigCodeBench-specific parallel TEP free phase (frozen-state proposals + centralized commit)."
            )
            free_history = _run_tep_parallel_free_phase_bigcodebench(
                dataset=args.dataset,
                system=system,
                trainable_components=trainable_components,
                train_pool=train_pool,
                rng=rng,
                critic_model=critic_model,
                task_specific_rubric=task_specific_rubric,
                free_iters=max(0, int(args.tep_free_phase_iters)),
                temp_min=float(args.tep_temp_min),
                temp_max=float(args.tep_temp_max),
                max_prompt_chars=max(200, int(args.tep_prompt_max_chars)),
                proximal_prompt_edit=bool(args.proximal_prompt_edit),
                proximal_eval_set=list(val_eval_set),
                ground_fields=list(system.ground_fields or []),
                logger=logger,
            )
        else:
            free_history = _run_tep_free_phase(
                dataset=args.dataset,
                system=system,
                trainable_components=trainable_components,
                train_pool=train_pool,
                rng=rng,
                critic_model=critic_model,
                task_specific_rubric=task_specific_rubric,
                free_iters=max(0, int(args.tep_free_phase_iters)),
                free_window=max(1, int(args.tep_free_phase_window)),
                free_var_epsilon=float(args.tep_free_phase_var_epsilon),
                free_target_score=float(args.tep_free_phase_target_score),
                temp_min=float(args.tep_temp_min),
                temp_max=float(args.tep_temp_max),
                max_prompt_chars=max(200, int(args.tep_prompt_max_chars)),
                proximal_prompt_edit=bool(args.proximal_prompt_edit),
                proximal_eval_set=list(val_eval_set),
                ground_fields=list(system.ground_fields or []),
                logger=logger,
            )
        history.extend(free_history)
        free_phase_val = _mean_score(system, val_eval_set)
        history.append(
            {
                "phase": "tep_free_summary",
                "step": 0,
                "val_mean": free_phase_val,
                "free_iterations": len(free_history),
            }
        )
        logger.info("TEP free-phase val mean: %.6f", free_phase_val)
        if (not math.isnan(free_phase_val)) and _metric_improved(free_phase_val, best_val):
            best_val = free_phase_val
            best_prompts = _snapshot_prompts(trainable_components)
            logger.info("New best val mean after free phase: %.6f", best_val)
        persist_progress("running", "tep_free_phase_complete")

        if _is_bigcodebench_dataset(args.dataset):
            logger.info(
                "Using BigCodeBench-specific parallel TEP nudged phase (joint TextGrad + parallel GEPA proposals + centralized commit)."
            )
            joint_history, joint_best_val, joint_best_prompts = _run_tep_joint_nudged_phase(
                dataset=args.dataset,
                tg=tg,
                backward_engine=backward_engine,
                critic_model=critic_model,
                system=system,
                trainable_components=trainable_components,
                train_pool=train_pool,
                val_eval_set=val_eval_set,
                rng=rng,
                train_steps=int(args.train_steps),
                train_examples_per_step=int(train_examples_per_step),
                val_check_interval=int(val_check_interval),
                feedback_mode=feedback_mode,
                feedback_summarizer=feedback_summarizer,
                feedback_summary_max_chars=int(args.feedback_summary_max_chars),
                nudged_beta=float(args.tep_nudged_beta),
                nudged_beta_decay=float(args.tep_nudged_beta_decay),
                evolution_val_size=int(args.tep_evolution_val_size),
                evolution_population=int(args.tep_evolution_population),
                evolution_case_budget=int(args.tep_evolution_case_budget),
                prompt_max_chars=int(args.tep_prompt_max_chars),
                proximal_prompt_edit=bool(args.proximal_prompt_edit),
                logger=logger,
                checkpoint_writer=lambda note: persist_progress("running", note),
            )
            history.extend(joint_history)
            if (not math.isnan(joint_best_val)) and _metric_improved(joint_best_val, best_val):
                best_val = joint_best_val
                best_prompts = dict(joint_best_prompts)
                logger.info("New best val mean after joint BigCodeBench TEP phase: %.6f", best_val)
        else:
            for comp_idx, (component_name, component, prompt_var) in enumerate(
                trainable_components, start=1
            ):
                component_optimizer = tg.TGD(parameters=[prompt_var], engine=backward_engine)
                component_best_val = _mean_score(system, val_eval_set)
                component_best_prompt = prompt_var.value
                component_current_val = component_best_val
                logger.info(
                    "TEP nudged phase component %d/%d `%s` | baseline val_mean=%.6f",
                    comp_idx,
                    len(trainable_components),
                    component_name,
                    component_best_val,
                )
                if (not math.isnan(component_best_val)) and _metric_improved(
                    component_best_val, best_val
                ):
                    best_val = component_best_val
                    best_prompts = _snapshot_prompts(trainable_components)

                for step in range(1, max(0, int(args.train_steps)) + 1):
                    beta = float(args.tep_nudged_beta) * (
                        float(args.tep_nudged_beta_decay) ** max(0, step - 1)
                    )
                    step_start_prompt = prompt_var.value
                    step_start_val = component_current_val
                    step_examples = _sample_subset(
                        train_pool, rng, min(train_examples_per_step, len(train_pool))
                    )
                    train_mean, updates_applied = _run_textgrad_updates(
                        tg=tg,
                        backward_engine=backward_engine,
                        optimizer=component_optimizer,
                        system=system,
                        step_examples=step_examples,
                        target_trainables=[(component_name, component, prompt_var)],
                        feedback_mode="standard",
                        feedback_summarizer=None,
                        feedback_summary_max_chars=int(args.feedback_summary_max_chars),
                    )

                    textgrad_prompt = prompt_var.value
                    textgrad_changed = textgrad_prompt != step_start_prompt
                    textgrad_attempted_val_mean = float("nan")
                    textgrad_proximal_decision = "disabled"
                    post_textgrad_val = step_start_val
                    if bool(args.proximal_prompt_edit):
                        if textgrad_changed:
                            textgrad_attempted_val_mean = _mean_score(system, val_eval_set)
                            if _metric_improved(textgrad_attempted_val_mean, step_start_val):
                                textgrad_proximal_decision = "accepted"
                                post_textgrad_val = textgrad_attempted_val_mean
                            else:
                                prompt_var.set_value(step_start_prompt)
                                textgrad_proximal_decision = "reverted"
                                post_textgrad_val = step_start_val
                        else:
                            textgrad_proximal_decision = "unchanged"
                            textgrad_attempted_val_mean = step_start_val
                            post_textgrad_val = step_start_val

                    evo_eval_size = min(int(args.tep_evolution_val_size), len(val_eval_set))
                    evo_eval_set = _sample_subset(val_eval_set, rng, evo_eval_size)
                    if not evo_eval_set:
                        evo_eval_set = list(val_eval_set)
                    failure_source = step_examples if step_examples else evo_eval_set
                    gepa_start_prompt = prompt_var.value
                    gepa_start_val = post_textgrad_val
                    evolved_prompt, evolved_score, evo_history = _evolve_prompt_with_gepa(
                        dataset=args.dataset,
                        system=system,
                        component_name=component_name,
                        component=component,
                        prompt_var=prompt_var,
                        evolution_model=critic_model,
                        beta=beta,
                        population=max(1, int(args.tep_evolution_population)),
                        evolution_eval_set=evo_eval_set,
                        failure_case_source=failure_source,
                        failure_case_budget=max(0, int(args.tep_evolution_case_budget)),
                        max_prompt_chars=max(200, int(args.tep_prompt_max_chars)),
                        ground_fields=list(system.ground_fields or []),
                    )
                    incumbent_evo_score = float(evo_history[0]["score"]) if evo_history else float("nan")
                    evolution_candidate_applied = False
                    if (
                        evolved_prompt
                        and evolved_prompt != prompt_var.value
                        and (not math.isnan(evolved_score))
                        and _metric_improved(evolved_score, incumbent_evo_score)
                    ):
                        prompt_var.set_value(evolved_prompt)
                        evolution_candidate_applied = True

                    should_val = bool(args.proximal_prompt_edit) or (
                        (step % val_check_interval == 0) or (step == int(args.train_steps))
                    )
                    gepa_attempted_val_mean = float("nan")
                    gepa_proximal_decision = "disabled"
                    val_mean = float("nan")
                    if bool(args.proximal_prompt_edit):
                        if prompt_var.value != gepa_start_prompt:
                            gepa_attempted_val_mean = _mean_score(system, val_eval_set)
                            if _metric_improved(gepa_attempted_val_mean, gepa_start_val):
                                gepa_proximal_decision = "accepted"
                                val_mean = gepa_attempted_val_mean
                            else:
                                prompt_var.set_value(gepa_start_prompt)
                                gepa_proximal_decision = "reverted"
                                val_mean = gepa_start_val
                        else:
                            gepa_proximal_decision = "unchanged"
                            gepa_attempted_val_mean = gepa_start_val
                            val_mean = gepa_start_val
                    elif should_val:
                        gepa_attempted_val_mean = _mean_score(system, val_eval_set)
                        val_mean = gepa_attempted_val_mean
                    if not math.isnan(val_mean):
                        component_current_val = val_mean
                    history.append(
                        {
                            "phase": "tep_nudged",
                            "component": component_name,
                            "component_index": comp_idx,
                            "step": step,
                            "beta": beta,
                            "train_mean": train_mean,
                            "val_mean": val_mean,
                            "train_examples_used": len(step_examples),
                            "updates_applied": updates_applied,
                            "textgrad_changed": textgrad_changed,
                            "textgrad_attempted_val_mean": textgrad_attempted_val_mean,
                            "textgrad_proximal_decision": textgrad_proximal_decision,
                            "evolution_candidate_applied": evolution_candidate_applied,
                            "evolution_applied": prompt_var.value != gepa_start_prompt,
                            "evolution_best_score": evolved_score,
                            "evolution_incumbent_score": incumbent_evo_score,
                            "gepa_attempted_val_mean": gepa_attempted_val_mean,
                            "gepa_proximal_decision": gepa_proximal_decision,
                            "proximal_baseline_val_mean": step_start_val,
                            "post_textgrad_val_mean": post_textgrad_val,
                            "evolution_candidates": evo_history,
                        }
                    )
                    logger.info(
                        "TEP `%s` step %d/%d | beta=%.4f | train=%.6f | val=%s | updates=%d/%d | tg_prox=%s%s | evo=%s | gepa_prox=%s%s",
                        component_name,
                        step,
                        args.train_steps,
                        beta,
                        train_mean,
                        f"{val_mean:.6f}" if not math.isnan(val_mean) else "skip",
                        updates_applied,
                        len(step_examples),
                        textgrad_proximal_decision,
                        (
                            f"({textgrad_attempted_val_mean:.6f})"
                            if bool(args.proximal_prompt_edit)
                            and not math.isnan(textgrad_attempted_val_mean)
                            and abs(textgrad_attempted_val_mean - step_start_val) > 1e-8
                            else ""
                        ),
                        "applied" if evolution_candidate_applied else "kept",
                        gepa_proximal_decision,
                        (
                            f"({gepa_attempted_val_mean:.6f})"
                            if bool(args.proximal_prompt_edit)
                            and not math.isnan(gepa_attempted_val_mean)
                            and (math.isnan(val_mean) or abs(gepa_attempted_val_mean - val_mean) > 1e-8)
                            else ""
                        ),
                    )

                    if (not math.isnan(val_mean)) and _metric_improved(val_mean, component_best_val):
                        component_best_val = val_mean
                        component_best_prompt = prompt_var.value
                        logger.info(
                            "TEP `%s` new local best val_mean=%.6f",
                            component_name,
                            component_best_val,
                        )
                    if (not math.isnan(val_mean)) and _metric_improved(val_mean, best_val):
                        best_val = val_mean
                        best_prompts = _snapshot_prompts(trainable_components)
                        logger.info("New global best val mean: %.6f", best_val)
                    persist_progress("running", f"tep_component_{component_name}_step_{step}")

                prompt_var.set_value(component_best_prompt)
                logger.info(
                    "TEP restored best prompt for component `%s` (val mean=%.6f).",
                    component_name,
                    component_best_val,
                )
    elif args.optimization_mode == "joint_sinks":
        optimizer = tg.TGD(
            parameters=[prompt_var for _, _, prompt_var in trainable_components],
            engine=backward_engine,
        )
        logger.info(
            "Optimization mode: joint_sinks (%d target component(s)).",
            len(sink_trainables),
        )
        for step in range(1, max(0, int(args.train_steps)) + 1):
            step_examples = _sample_subset(
                train_pool, rng, min(train_examples_per_step, len(train_pool))
            )
            train_mean, updates_applied = _run_textgrad_updates(
                tg=tg,
                backward_engine=backward_engine,
                optimizer=optimizer,
                system=system,
                step_examples=step_examples,
                target_trainables=sink_trainables,
                feedback_mode=feedback_mode,
                feedback_summarizer=feedback_summarizer,
                feedback_summary_max_chars=int(args.feedback_summary_max_chars),
            )

            should_val = (step % val_check_interval == 0) or (step == int(args.train_steps))
            val_mean = _mean_score(system, val_eval_set) if should_val else float("nan")
            history.append(
                {
                    "step": step,
                    "train_mean": train_mean,
                    "val_mean": val_mean,
                    "train_examples_used": len(step_examples),
                    "updates_applied": updates_applied,
                    "target_components": [name for name, _, _ in sink_trainables],
                }
            )
            logger.info(
                "Step %d/%d | train_mean=%.6f | val_mean=%s | updates=%d/%d",
                step,
                args.train_steps,
                train_mean,
                f"{val_mean:.6f}" if not math.isnan(val_mean) else "skip",
                updates_applied,
                len(step_examples),
            )
            if (not math.isnan(val_mean)) and _metric_improved(val_mean, best_val):
                best_val = val_mean
                best_prompts = _snapshot_prompts(trainable_components)
                logger.info("New best val mean: %.6f", best_val)
    elif args.optimization_mode == "global_stepwise":
        optimizer = tg.TGD(
            parameters=[prompt_var for _, _, prompt_var in trainable_components],
            engine=backward_engine,
        )
        logger.info(
            "Optimization mode: global_stepwise (%d trainable component(s), reverse-order feedback).",
            len(trainable_components),
        )
        for step in range(1, max(0, int(args.train_steps)) + 1):
            step_examples = _sample_subset(
                train_pool, rng, min(train_examples_per_step, len(train_pool))
            )
            train_mean, updates_applied = _run_textgrad_updates(
                tg=tg,
                backward_engine=backward_engine,
                optimizer=optimizer,
                system=system,
                step_examples=step_examples,
                target_trainables=trainable_components,
                feedback_mode=feedback_mode,
                feedback_summarizer=feedback_summarizer,
                feedback_summary_max_chars=int(args.feedback_summary_max_chars),
            )

            should_val = (step % val_check_interval == 0) or (step == int(args.train_steps))
            val_mean = _mean_score(system, val_eval_set) if should_val else float("nan")
            history.append(
                {
                    "step": step,
                    "train_mean": train_mean,
                    "val_mean": val_mean,
                    "train_examples_used": len(step_examples),
                    "updates_applied": updates_applied,
                    "target_components": [name for name, _, _ in trainable_components],
                    "feedback_mode": feedback_mode,
                }
            )
            logger.info(
                "Step %d/%d | train_mean=%.6f | val_mean=%s | updates=%d/%d",
                step,
                args.train_steps,
                train_mean,
                f"{val_mean:.6f}" if not math.isnan(val_mean) else "skip",
                updates_applied,
                len(step_examples),
            )
            if (not math.isnan(val_mean)) and _metric_improved(val_mean, best_val):
                best_val = val_mean
                best_prompts = _snapshot_prompts(trainable_components)
                logger.info("New best val mean: %.6f", best_val)
    else:
        logger.info(
            "Optimization mode: component_wise (%d trainable component(s)).",
            len(trainable_components),
        )
        for comp_idx, (component_name, component, prompt_var) in enumerate(
            trainable_components, start=1
        ):
            component_optimizer = tg.TGD(parameters=[prompt_var], engine=backward_engine)
            component_best_val = _mean_score(system, val_eval_set)
            component_best_prompt = prompt_var.value

            logger.info(
                "Component %d/%d `%s` | baseline val_mean=%.6f",
                comp_idx,
                len(trainable_components),
                component_name,
                component_best_val,
            )

            if (not math.isnan(component_best_val)) and _metric_improved(
                component_best_val, best_val
            ):
                best_val = component_best_val
                best_prompts = _snapshot_prompts(trainable_components)

            for step in range(1, max(0, int(args.train_steps)) + 1):
                step_examples = _sample_subset(
                    train_pool, rng, min(train_examples_per_step, len(train_pool))
                )
                train_mean, updates_applied = _run_textgrad_updates(
                    tg=tg,
                    backward_engine=backward_engine,
                    optimizer=component_optimizer,
                    system=system,
                    step_examples=step_examples,
                    target_trainables=[(component_name, component, prompt_var)],
                    feedback_mode=feedback_mode,
                    feedback_summarizer=feedback_summarizer,
                    feedback_summary_max_chars=int(args.feedback_summary_max_chars),
                )

                should_val = (step % val_check_interval == 0) or (step == int(args.train_steps))
                val_mean = _mean_score(system, val_eval_set) if should_val else float("nan")
                history.append(
                    {
                        "component": component_name,
                        "component_index": comp_idx,
                        "step": step,
                        "train_mean": train_mean,
                        "val_mean": val_mean,
                        "train_examples_used": len(step_examples),
                        "updates_applied": updates_applied,
                    }
                )
                logger.info(
                    "Component `%s` step %d/%d | train_mean=%.6f | val_mean=%s | updates=%d/%d",
                    component_name,
                    step,
                    args.train_steps,
                    train_mean,
                    f"{val_mean:.6f}" if not math.isnan(val_mean) else "skip",
                    updates_applied,
                    len(step_examples),
                )

                if (not math.isnan(val_mean)) and _metric_improved(val_mean, component_best_val):
                    component_best_val = val_mean
                    component_best_prompt = prompt_var.value
                    logger.info(
                        "Component `%s` new local best val_mean=%.6f",
                        component_name,
                        component_best_val,
                    )

                if (not math.isnan(val_mean)) and _metric_improved(val_mean, best_val):
                    best_val = val_mean
                    best_prompts = _snapshot_prompts(trainable_components)
                    logger.info("New global best val mean: %.6f", best_val)

            prompt_var.set_value(component_best_prompt)
            logger.info(
                "Restored best prompt for component `%s` (val mean=%.6f).",
                component_name,
                component_best_val,
            )

    _restore_prompts(trainable_components, best_prompts)
    logger.info("Restored best prompts (val mean=%.6f).", best_val)
    persist_progress("running", "best_prompts_restored")

    if args.skip_final_eval:
        logger.info(
            "Skipping final eval; writing metrics from best validation snapshot (best_val=%.6f).",
            best_val,
        )
        val_metrics = {
            "mean": best_val,
            "std": 0.0,
            "trial_0": best_val,
            "skipped_final_eval": True,
            "source": "best_val_snapshot",
        }
        final_metrics = {
            "mean": best_val,
            "std": 0.0,
            "trial_0": best_val,
            "skipped_final_eval": True,
            "source": "best_val_snapshot",
        }
        preds = []
    else:
        split_dataset_full = valset if args.split == "val" else testset
        final_split_dataset = _sample_subset(
            rows=split_dataset_full,
            rng=rng,
            n=args.final_split_eval_size
            if args.final_split_eval_size is not None
            else len(split_dataset_full),
        )
        final_val_dataset = _sample_subset(
            rows=valset,
            rng=rng,
            n=args.final_val_eval_size if args.final_val_eval_size is not None else len(valset),
        )
        logger.info(
            "Final eval subset sizes | val=%d/%d | %s=%d/%d",
            len(final_val_dataset),
            len(valset),
            args.split,
            len(final_split_dataset),
            len(split_dataset_full),
        )

        final_metrics, preds = eval_system(
            system=system,
            testset=final_split_dataset,
            num_repeat=args.num_repeat,
        )
        val_metrics, _ = eval_system(system=system, testset=final_val_dataset, num_repeat=1)

    with open(osp.join(run_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, sort_keys=True)
    with open(osp.join(run_dir, "best_prompts.json"), "w", encoding="utf-8") as f:
        json.dump(best_prompts, f, indent=2, sort_keys=True)
    with open(osp.join(run_dir, "searchable_variables_before.json"), "w", encoding="utf-8") as f:
        json.dump(searchable_snapshot_before, f, indent=2, sort_keys=True, default=str)
    with open(osp.join(run_dir, "searchable_variables_after.json"), "w", encoding="utf-8") as f:
        json.dump(searchable_snapshot_after, f, indent=2, sort_keys=True, default=str)
    with open(osp.join(run_dir, "hyperparam_tuning_history.json"), "w", encoding="utf-8") as f:
        json.dump(tune_history, f, indent=2, sort_keys=True, default=str)
    with open(osp.join(run_dir, "val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2, sort_keys=True)
    with open(osp.join(run_dir, f"{args.split}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2, sort_keys=True)
    try:
        with open(osp.join(run_dir, f"{args.split}_preds.json"), "w", encoding="utf-8") as f:
            json.dump([getattr(p, "__dict__", None) for p in preds], f, indent=2)
    except Exception:
        pass

    logger.info("Validation metrics (best prompts): %s", json.dumps(val_metrics, indent=2, sort_keys=True))
    logger.info(
        "Final %s metrics (best prompts): %s",
        args.split,
        json.dumps(final_metrics, indent=2, sort_keys=True),
    )
    persist_progress("completed", "final_metrics_written")


if __name__ == "__main__":
    main()
