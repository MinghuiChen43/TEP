import importlib
import sys
import types
import unittest


class StarkWorkflowTests(unittest.TestCase):
    def test_final_scorer_orders_scores_by_numeric_key(self):
        from tep.tasks.stark.common import FinalScorer

        scorer = FinalScorer()
        result = scorer.forward(
            question="q",
            candidate_ids=[11, 12, 13, 14, 15],
            emb_scores=[0.0, 0.0, 0.0, 0.0, 0.0],
            relation_scores='{"5": 0.9, "1": 0.1, "2": 0.2, "3": 0.3, "4": 0.4}',
            text_scores='{"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0}',
        )
        self.assertEqual(result["final_scores"], [0.01, 0.02, 0.03, 0.04, 0.09])

    def test_final_scorer_respects_variable_candidate_count(self):
        from tep.tasks.stark.common import FinalScorer

        scorer = FinalScorer()
        result = scorer.forward(
            question="q",
            candidate_ids=[21, 22, 23],
            emb_scores=[0.0, 0.0, 0.0],
            relation_scores='{"1": 0.5, "2": 0.2, "3": 0.1}',
            text_scores='{"1": 0.0, "2": 0.0, "3": 0.0}',
        )
        self.assertEqual(result["final_scores"], [0.05, 0.02, 0.01])

    def test_final_scorer_preserves_ordered_five_candidate_behavior(self):
        from tep.tasks.stark.common import FinalScorer

        scorer = FinalScorer()
        result = scorer.forward(
            question="q",
            candidate_ids=[31, 32, 33, 34, 35],
            emb_scores=[0.5, 0.4, 0.3, 0.2, 0.1],
            relation_scores='{"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}',
            text_scores='{"1": 5, "2": 4, "3": 3, "4": 2, "5": 1}',
        )
        self.assertEqual(result["final_scores"], [1.1, 1.0, 0.9, 0.8, 0.7])

    def test_workflow_prompts_preserve_default_five_candidate_wording_and_add_fallback(self):
        fake_textgrad = types.ModuleType("textgrad")

        class FakeBlackboxLLM:
            def __init__(self, engine, system_prompt):
                self.engine = engine
                self.system_prompt = system_prompt

            def __call__(self, input_var):
                return input_var

        fake_textgrad.get_engine = lambda *_args, **_kwargs: object()
        fake_textgrad.BlackboxLLM = FakeBlackboxLLM

        sys.modules["textgrad"] = fake_textgrad
        sys.modules.pop("tep.tasks.stark.workflow", None)
        workflow_module = importlib.import_module("tep.tasks.stark.workflow")

        system = workflow_module.build_workflow()
        relation_prompt = system.components["relation_scorer"].blackboxllm.system_prompt.lower()
        text_prompt = system.components["text_scorer"].blackboxllm.system_prompt.lower()

        self.assertIn("score 5 candidates", relation_prompt)
        self.assertIn("score 5 candidates", text_prompt)
        self.assertIn("more or fewer candidates", relation_prompt)
        self.assertIn("more or fewer candidates", text_prompt)


if __name__ == "__main__":
    unittest.main()
