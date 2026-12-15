import unittest
from studies.gsm8k.score import extract, grade, number


class FinalNumberTests(unittest.TestCase):
    def test_explicit_decimal_and_thousands(self):
        self.assertTrue(grade("Final answer: $1,200", "1200", "stop")["correct"])
        self.assertTrue(grade("Final answer: -1.50", "-1.5", "stop")["correct"])

    def test_do_not_take_a_random_intermediate_number(self):
        self.assertIsNone(extract("First I get 2. Then I multiply by 3.")[0])

    def test_truncated_answer_is_not_credited(self):
        result = grade("Final answer: 12", "12", "length")
        self.assertFalse(result["correct"])
        self.assertTrue(result["matched_even_if_truncated"])

    def test_last_explicit_answer_controls(self):
        self.assertFalse(
            grade("Final answer: 12\nFinal answer: 13", "12", "stop")["correct"]
        )

    def test_ambiguous_answer_is_not_credited(self):
        self.assertIsNone(extract("Final answer: 12 or 13")[0])

    def test_internal_currency_symbol_is_not_a_number(self):
        with self.assertRaises(ValueError):
            number("1$2")

    def test_plain_number(self):
        self.assertTrue(grade("1200", "1,200", "stop")["correct"])
