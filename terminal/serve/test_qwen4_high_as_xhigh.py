"""qwen4_high_as_xhigh: high (or no level) renders as xhigh; off and low stay. Run: python -m serve.test_qwen4_high_as_xhigh"""
import unittest
from serve import qwen4_dialect as q


class HighAsXhigh(unittest.TestCase):
    def tearDown(self):
        q.HIGH_AS_XHIGH = False

    def test_off_by_default(self):
        self.assertEqual(q.template_kwargs({}), {})
        self.assertEqual(q.template_kwargs({"reasoning_effort": "high"}), {"reasoning_effort": "high"})

    def test_on(self):
        q.HIGH_AS_XHIGH = True
        for kw in ({}, {"reasoning_effort": "high"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "xhigh"}):
            self.assertEqual(q.template_kwargs(kw), {"reasoning_effort": "xhigh"})
        self.assertEqual(q.template_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        for kw in ({"enable_thinking": False}, {"reasoning_effort": "off"}, {"enable_thinking": False, "reasoning_effort": "high"}):
            self.assertEqual(q.template_kwargs(kw), {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
