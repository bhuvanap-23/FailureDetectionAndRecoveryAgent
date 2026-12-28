import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from detector import CANON, ROOT, Detector, verified
from train import generate
from workflow import CASES, build, close, run


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Detector()
        cls.g = build(cls.d, 0)

    def test_all_routes(self):
        expected = [
            "Contradiction",
            "Tool failure",
            "Wrong order",
            "Wrong tool",
            "Missing evidence",
            "Loop",
            "Tool failure",
            "Normal",
            "Normal",
        ]
        for case, label in zip(CASES, expected, strict=True):
            with self.subTest(case=case):
                r, cfg = run(self.g, case)
                self.assertEqual(r["events"][0]["prediction"], label)
                if case == "Persistent timeout":
                    continue
                self.assertTrue(verified(r["event"]))
                self.assertEqual(r["outcome"], "Verified")
                self.assertEqual(
                    r["response"],
                    CANON["paid" if case == "Correct paid" else "pending"],
                )

    def test_resume_and_limit(self):
        r, cfg = run(self.g, "Persistent timeout")
        self.assertEqual((r["calls"], r["retries"], r["response"]), (3, 2, ""))
        self.assertEqual(self.g.get_state(cfg).next, ("review",))
        closed = close(self.g, cfg)
        self.assertEqual(
            (closed["calls"], closed["response"], closed["outcome"]),
            (3, "", "Closed unresolved"),
        )

    def test_wrong_order_never_read(self):
        r, _ = run(self.g, "Wrong order")
        self.assertEqual(r["events"][0]["repeats"], 0)
        self.assertEqual(r["calls"], 1)

    def test_no_reread_on_contradiction(self):
        r, _ = run(self.g, "False success")
        self.assertEqual(r["calls"], 1)
        self.assertIn("Rebuild", r["trail"])

    def test_model_miss_cannot_release_false_answer(self):
        with patch.object(self.d, "predict", return_value=("Normal", 0.999)):
            r, _ = run(self.g, "False success")
            self.assertEqual((r["outcome"], r["response"]), ("Review", ""))

    def test_custom(self):
        r, _ = run(self.g, "Correct paid", custom=CANON["pending"])
        self.assertEqual(r["response"], CANON["paid"])
        self.assertEqual(r["events"][0]["stage"], "Draft check")

    def test_low_score(self):
        with patch.object(self.d, "predict", return_value=("Normal", 0.45)):
            r, _ = run(self.g, "Correct paid")
            self.assertEqual(r["outcome"], "Review")

    def test_live_draft_stub(self):
        with patch("workflow.live_draft", return_value=CANON["paid"]):
            r, _ = run(self.g, "Correct pending", True)
            self.assertEqual(r["response"], CANON["pending"])

    def test_data(self):
        rows = list(generate())
        self.assertEqual(len(rows), 7000)
        splits = {
            k: {r["family"] for r in rows if r["split"] == k}
            for k in ("train", "validation", "test")
        }
        self.assertEqual(
            len(set.union(*splits.values())), sum(map(len, splits.values()))
        )
        self.assertTrue(all("label" not in r["event"] for r in rows))

    def test_dashboard(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "8 / 9")
        app.selectbox[0].select("Persistent timeout")
        app.button[0].click().run()
        self.assertEqual(app.metric[0].value, "0 / 1")
        app.button[2].click().run()
        self.assertEqual(app.metric[2].value, "0")
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "8 / 9")


if __name__ == "__main__":
    unittest.main()
