import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from generate import generate


class GenerationBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Mock(eos_token_id=2)
        self.tokenizer.return_value = SimpleNamespace(input_ids=np.array([[3, 4]]))
        self.tokenizer.decode.side_effect = lambda ids: ids
        self.model = Mock()

    def predictions(self, *tokens):
        # A prediction past the budget exhausts the iterator and fails the test.
        self.model.predict.side_effect = [
            {"logits": np.eye(8)[[token]].reshape(1, 1, 8)} for token in tokens
        ]

    def test_budget(self):
        self.predictions(5, 6)
        self.assertEqual(generate(self.model, "prompt", self.tokenizer, 2), [3, 4, 5, 6])
        self.assertEqual(self.model.predict.call_count, 2)

    def test_zero_budget(self):
        self.assertEqual(generate(self.model, "prompt", self.tokenizer, 0), [3, 4])
        self.model.make_state.assert_not_called()
        self.model.predict.assert_not_called()

    def test_early_eos(self):
        self.predictions(5, 2)
        self.assertEqual(generate(self.model, "prompt", self.tokenizer, 4), [3, 4, 5])
        self.assertEqual(self.model.predict.call_count, 2)

    def test_negative_budget(self):
        with self.assertRaises(ValueError):
            generate(self.model, "prompt", self.tokenizer, -1)
        self.model.predict.assert_not_called()
