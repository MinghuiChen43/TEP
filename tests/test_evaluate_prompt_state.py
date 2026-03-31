import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


def _install_dependency_stubs() -> None:
    yaml_module = types.ModuleType("yaml")
    yaml_module.safe_load = lambda stream: json.loads(stream.read())

    dotenv_module = types.ModuleType("dotenv")
    dotenv_module.load_dotenv = lambda *_args, **_kwargs: False

    numpy_module = types.ModuleType("numpy")
    numpy_module.float32 = float
    numpy_module.ndarray = list

    sys.modules["yaml"] = yaml_module
    sys.modules["dotenv"] = dotenv_module
    sys.modules["numpy"] = numpy_module


def _fake_textgrad_module() -> types.ModuleType:
    module = types.ModuleType("textgrad")

    class Variable:
        def __init__(self, value, requires_grad=True, role_description=""):
            self.value = value
            self.requires_grad = requires_grad
            self._role_description = role_description

        def set_value(self, value):
            self.value = value

        def get_role_description(self):
            return self._role_description

        def set_role_description(self, value):
            self._role_description = value

    module.Variable = Variable
    return module


def _import_evaluate_module():
    _install_dependency_stubs()
    sys.modules["textgrad"] = _fake_textgrad_module()
    sys.modules.pop("tep.cli.evaluate", None)
    return importlib.import_module("tep.cli.evaluate")


class EvaluatePromptStateTests(unittest.TestCase):
    def test_cli_aliases_store_prompt_state_path(self):
        evaluate = _import_evaluate_module()

        with mock.patch.object(
            sys,
            "argv",
            ["evaluate.py", "--dataset", "hotpotqa", "--system_state_dict_path", "state.json"],
        ):
            args = evaluate._parse_args()
        self.assertEqual(args.system_state_dict_path, "state.json")

        with mock.patch.object(
            sys,
            "argv",
            ["evaluate.py", "--dataset", "hotpotqa", "--initial_prompt_state", "legacy.json"],
        ):
            args = evaluate._parse_args()
        self.assertEqual(args.system_state_dict_path, "legacy.json")

    def test_main_restores_prompt_state_from_config(self):
        evaluate = _import_evaluate_module()
        captured = {}

        class FakeLogger:
            def info(self, *_args, **_kwargs):
                return None

        class FakeComponent:
            def __init__(self):
                self.description = "component"
                self.input_fields = []
                self.output_fields = ["answer"]
                self.blackboxllm = types.SimpleNamespace(
                    system_prompt="old prompt",
                    llm_call=types.SimpleNamespace(system_prompt="old prompt"),
                )

        workflow = types.SimpleNamespace(
            execution_order=["answerer"],
            components={"answerer": FakeComponent()},
        )

        def fake_eval_system(system, testset, num_repeat):
            prompt = system.components["answerer"].blackboxllm.system_prompt
            captured["prompt"] = getattr(prompt, "value", prompt)
            return {"mean": 1.0, "std": 0.0}, []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            state_path = tmp_path / "prompt_state.json"
            state_path.write_text(json.dumps({"answerer": "new prompt"}), encoding="utf-8")

            config_path = tmp_path / "eval.yaml"
            config_path.write_text(
                json.dumps(
                    {
                        "dataset": "hotpotqa",
                        "workflow_name": "dummy",
                        "system_state_dict_path": str(state_path),
                    }
                ),
                encoding="utf-8",
            )

            evaluate.registered_workflows = {"dummy": lambda **_kwargs: workflow}
            evaluate.registered_datasets = {"hotpotqa": lambda **_kwargs: ([], [], [])}
            evaluate.eval_system = fake_eval_system
            evaluate.setup_logger = lambda *_args, **_kwargs: FakeLogger()

            with mock.patch.object(
                sys,
                "argv",
                [
                    "evaluate.py",
                    str(config_path),
                    "--output_dir",
                    str(tmp_path / "outputs"),
                ],
            ):
                evaluate.main()

        self.assertEqual(captured["prompt"], "new prompt")

    def test_main_without_prompt_state_keeps_original_prompt(self):
        evaluate = _import_evaluate_module()
        captured = {}

        class FakeLogger:
            def info(self, *_args, **_kwargs):
                return None

        class FakeComponent:
            def __init__(self):
                self.description = "component"
                self.input_fields = []
                self.output_fields = ["answer"]
                self.blackboxllm = types.SimpleNamespace(
                    system_prompt="baseline prompt",
                    llm_call=types.SimpleNamespace(system_prompt="baseline prompt"),
                )

        workflow = types.SimpleNamespace(
            execution_order=["answerer"],
            components={"answerer": FakeComponent()},
        )

        def fake_eval_system(system, testset, num_repeat):
            prompt = system.components["answerer"].blackboxllm.system_prompt
            captured["prompt"] = getattr(prompt, "value", prompt)
            return {"mean": 1.0, "std": 0.0}, []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            config_path = tmp_path / "eval.yaml"
            config_path.write_text(
                json.dumps(
                    {
                        "dataset": "hotpotqa",
                        "workflow_name": "dummy",
                    }
                ),
                encoding="utf-8",
            )

            evaluate.registered_workflows = {"dummy": lambda **_kwargs: workflow}
            evaluate.registered_datasets = {"hotpotqa": lambda **_kwargs: ([], [], [])}
            evaluate.eval_system = fake_eval_system
            evaluate.setup_logger = lambda *_args, **_kwargs: FakeLogger()

            with mock.patch.object(
                sys,
                "argv",
                [
                    "evaluate.py",
                    str(config_path),
                    "--output_dir",
                    str(tmp_path / "outputs"),
                ],
            ):
                evaluate.main()

        self.assertEqual(captured["prompt"], "baseline prompt")


if __name__ == "__main__":
    unittest.main()
