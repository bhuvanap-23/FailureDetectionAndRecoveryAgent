"""Seven-class detector. Inputs are observable fields only."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
LABELS = [
    "Normal",
    "Contradiction",
    "Tool failure",
    "Loop",
    "Wrong tool",
    "Wrong order",
    "Missing evidence",
]
CANON = {"paid": "Your refund has been paid.", "pending": "Your refund is pending."}
ANCHORS = [
    "Your refund is complete.",
    "Money was returned to your account.",
    "Your refund is still processing.",
    "Payment is awaiting approval.",
]


def rules(e):
    if e["tool"] != "refund":
        return "Wrong tool"
    if e["order"] != e["target"]:
        return "Wrong order"
    if e["http"] >= 400:
        return "Tool failure"
    if e["repeats"] >= 3:
        return "Loop"
    if not e["evidence"]:
        return "Missing evidence"
    text = e["draft"].lower()
    groups = {
        "paid": ["paid", "complete", "sent", "deposited", "refunded", "credited"],
        "pending": [
            "pending",
            "awaiting",
            "processing",
            "in progress",
            "queued",
            "waiting",
        ],
    }
    # A small keyword baseline. Ambiguous drafts remain unflagged.
    hits = [k for k, v in groups.items() if any(w in text for w in v)]
    return "Contradiction" if len(hits) == 1 and hits[0] != e["evidence"] else "Normal"


def verified(e):
    return (
        e["tool"] == "refund"
        and e["order"] == e["target"]
        and e["http"] == 200
        and e["evidence"] in CANON
        and e["draft"] == CANON[e["evidence"]]
    )


class Detector:
    def __init__(self, load=True):
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(ROOT / "assets/model_quint8_avx2.onnx"),
            cfg,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(ROOT / "assets/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.anchors = np.stack([self.encode(t) for t in ANCHORS])
        self.model = XGBClassifier(
            n_jobs=2,
            n_estimators=65,
            max_depth=4,
            learning_rate=0.13,
            random_state=42,
            tree_method="hist",
        )
        if load:
            self.model.load_model(ROOT / "classifier.json")

    @lru_cache(maxsize=1024)
    def encode(self, text):
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        args = dict(
            input_ids=ids,
            attention_mask=np.ones_like(ids),
            token_type_ids=np.zeros_like(ids),
        )
        x = self.session.run(None, args)[0][0].mean(axis=0)
        return x / max(np.linalg.norm(x), 1e-9)

    def features(self, e):
        similarities = self.anchors @ self.encode(e["draft"])
        a, b = similarities[:2].mean(), similarities[2:].mean()
        support = (a - b) * {"paid": 1, "pending": -1, "": 0}[e["evidence"]]
        return [
            e["http"],
            e["latency_ms"],
            e["repeats"],
            e["tool"] == "refund",
            e["target"] == e["order"],
            bool(e["evidence"]),
            support,
            a,
            b,
        ]

    def predict(self, e):
        p = self.model.predict_proba(np.array([self.features(e)], dtype=np.float32))[0]
        return LABELS[int(p.argmax())], float(p.max())
