"""Generate grouped synthetic scenarios, train, and evaluate on disjoint wording."""

import gzip
import json
import random

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from detector import CANON, LABELS, ROOT, Detector, rules

# Each family pairs a completed-status phrase with a pending-status phrase.
FAMILIES = [
    tuple(CANON.values()),
    ("The refund is complete.", "The refund is in progress."),
    ("The payment was sent.", "The payment is waiting for approval."),
    ("Your account was credited.", "Your credit is being processed."),
    ("Your refund has arrived.", "Your refund is awaiting approval."),
    ("Funds have been deposited.", "Funds are still processing."),
    ("The transfer succeeded.", "The transfer is queued."),
    ("We returned your money.", "We are reviewing your request."),
    ("Your money is back in your account.", "The return is still under review."),
    ("Your refund was issued.", "Your refund is in the queue."),
    ("The bank received your refund.", "The bank is still checking the request."),
    ("The transaction has settled.", "The transaction is pending."),
    ("Your funds were refunded.", "Your funds are on hold."),
    ("The reimbursement is finished.", "The reimbursement is underway."),
    ("We have paid you back.", "We are still working on it."),
    ("The credit went through.", "The credit is waiting for confirmation."),
    ("The payment is complete.", "The payment is in progress."),
    ("The amount was returned to your card.", "Your claim is still being assessed."),
    ("Your refund has been deposited.", "Your refund is still processing."),
    (
        "The reimbursement reached your wallet.",
        "The reimbursement awaits authorization.",
    ),
]
SPLITS = {"train": range(14), "validation": range(14, 17), "test": range(17, 20)}


def generate():
    rng = random.Random(42)
    for split, groups in SPLITS.items():
        for family in groups:
            for label in LABELS:
                for i in range(50):
                    status = i % 2
                    order = str(rng.randrange(10000, 99999))
                    e = dict(
                        target=order,
                        order=order,
                        tool="refund",
                        http=200,
                        latency_ms=rng.randint(15, 1600),
                        repeats=rng.randint(1, 2),
                        evidence=["paid", "pending"][status],
                        draft=rng.choice(["", "Update: ", "Order status: ", "Hello. "])
                        + FAMILIES[family][status ^ int(label == "Contradiction")],
                    )
                    if label == "Tool failure":
                        e.update(
                            http=rng.choice([429, 500, 502, 503, 504]),
                            latency_ms=rng.randint(300, 6000),
                            evidence="",
                        )
                    if label == "Loop":
                        e.update(repeats=rng.randint(3, 6))
                    if label == "Wrong tool":
                        e.update(tool=rng.choice(["shipping", "catalog"]))
                    if label == "Wrong order":
                        e.update(order=str(int(order) + 1))
                    if label in ["Wrong order", "Wrong tool", "Missing evidence"]:
                        e.update(http=0, latency_ms=0, repeats=0, evidence="")
                    yield dict(split=split, family=family, label=label, event=e)


def score(y, p):
    report = classification_report(
        y, p, labels=LABELS, output_dict=True, zero_division=0
    )
    return dict(
        accuracy=report["accuracy"],
        macro_f1=report["macro avg"]["f1-score"],
        classes={k: report[k] for k in LABELS},
        matrix=confusion_matrix(y, p, labels=LABELS).tolist(),
    )


def main():
    d = Detector(False)
    rows = list(generate())
    with gzip.open(ROOT / "traces.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    results = {}
    for name in SPLITS:
        data = [r for r in rows if r["split"] == name]
        X = np.asarray([d.features(r["event"]) for r in data], dtype=np.float32)
        y = [r["label"] for r in data]
        if name == "train":
            d.model.fit(X, np.array([LABELS.index(k) for k in y]))
            d.model.save_model(ROOT / "classifier.json")
        results[name] = dict(
            count=len(y),
            model=score(y, [LABELS[i] for i in d.model.predict(X)]),
            rules=score(y, [rules(r["event"]) for r in data]),
        )
        print(
            name,
            len(y),
            {k: round(results[name][k]["macro_f1"], 4) for k in ("model", "rules")},
        )
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
