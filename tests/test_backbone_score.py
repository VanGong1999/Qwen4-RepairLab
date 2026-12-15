import unittest
from studies.backbone.score import canonical, parse


class TypedJSONTests(unittest.TestCase):
    def test_primitive_types_remain_distinct(self):
        self.assertNotEqual(canonical({"value": True}), canonical({"value": 1}))
        self.assertNotEqual(canonical({"value": 1.0}), canonical({"value": 1}))
        self.assertNotEqual(canonical({"value": "1"}), canonical({"value": 1}))

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            parse('{"rows": [], "rows": [{"value": 1}]}')

    def test_nonfinite_numbers_are_rejected(self):
        for text in ['{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)

    def test_object_order_is_ignored_but_array_order_is_retained(self):
        self.assertEqual(canonical({"b": 2, "a": 1}), canonical({"a": 1, "b": 2}))
        self.assertNotEqual(canonical({"rows": [1, 2]}), canonical({"rows": [2, 1]}))
