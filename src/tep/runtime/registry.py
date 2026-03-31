import importlib
from functools import partial


DATASET_MODULES = {
    "hotpotqa": "tep.tasks.hotpotqa.dataset",
    "pubmed": "tep.tasks.pubmed.dataset",
    "stark": "tep.tasks.stark.dataset",
    "bigcodebench": "tep.tasks.bigcodebench.dataset",
}

WORKFLOW_MODULES = {
    "hotpotqa": "tep.tasks.hotpotqa.workflow",
    "pubmed": "tep.tasks.pubmed.workflow",
    "stark": "tep.tasks.stark.workflow",
    "bigcodebench": "tep.tasks.bigcodebench.workflow",
}


def _load_dataset(module_path: str, **kwargs):
    module = importlib.import_module(module_path)
    return module.dataset_engine(**kwargs)


def _load_workflow(module_path: str, **kwargs):
    module = importlib.import_module(module_path)
    builder = getattr(module, "build_workflow", None) or getattr(module, "system_engine")
    return builder(**kwargs)


registered_datasets = {
    name: partial(_load_dataset, module_path) for name, module_path in DATASET_MODULES.items()
}

registered_workflows = {
    name: partial(_load_workflow, module_path) for name, module_path in WORKFLOW_MODULES.items()
}

