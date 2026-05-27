import sys
import textwrap
import unittest
from pathlib import Path


APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))
from judge import run_submission  # noqa: E402


class JudgeRunnerTest(unittest.TestCase):
    def test_class_runner_splits_constructor_and_forward_args(self):
        code = """
            import torch

            class MultiInputLayer:
                def __init__(self, scale, bias):
                    self.scale = scale
                    self.bias = bias

                def forward(self, left, right):
                    return (left + right) * self.scale + self.bias
        """

        result = run_submission(
            textwrap.dedent(code),
            [
                {
                    "name": "multi input forward",
                    "input": "2\n1\ntorch.tensor([3.0])\ntorch.tensor([4.0])",
                    "expectedOutput": "[15.0]",
                }
            ],
        )

        self.assertEqual([], [case for case in result["results"] if not case["ok"]])

    def test_structural_expected_outputs_compare_supported_objects(self):
        linear_code = """
            import torch

            class SimpleLinear:
                def __init__(self, in_features, out_features):
                    self.weight = torch.zeros(out_features, in_features)
                    self.bias = torch.zeros(out_features)
        """

        optimizer_code = """
            import torch

            class MyAdam:
                def __init__(self, params, lr=1e-3):
                    self.params = list(params)
                    self.lr = lr
        """

        linear_result = run_submission(
            textwrap.dedent(linear_code),
            [
                {
                    "name": "linear metadata",
                    "input": "8\n4",
                    "expectedOutput": "weight:(4, 8) bias:(4,)",
                }
            ],
        )
        optimizer_result = run_submission(
            textwrap.dedent(optimizer_code),
            [
                {
                    "name": "optimizer metadata",
                    "input": "[torch.tensor([1.0])]\n0.01",
                    "expectedOutput": "MyAdam(lr=0.01)",
                },
            ],
        )

        self.assertEqual([], [case for case in linear_result["results"] if not case["ok"]])
        self.assertEqual([], [case for case in optimizer_result["results"] if not case["ok"]])


if __name__ == "__main__":
    unittest.main()
