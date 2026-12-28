"""Read-only refund workflow. Fault injection stays outside the classifier."""

import os
import time
import uuid
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from detector import CANON, rules, verified

CASES = [
    "False success",
    "Temporary timeout",
    "Wrong order",
    "Wrong tool",
    "Missing evidence",
    "Repeated lookup",
    "Persistent timeout",
    "Correct pending",
    "Correct paid",
]
DB = {"12345": "pending", "67890": "paid"}


class State(TypedDict, total=False):
    custom: str
    case: str
    target: str
    live: bool
    attempts: int
    calls: int
    events: list
    trail: list
    event: dict
    action: str
    reason: str
    outcome: str
    response: str
    retries: int


def live_draft(target, status):
    from openai import OpenAI
    from pydantic import BaseModel

    class Draft(BaseModel):
        status: Literal["paid", "pending", "unknown"]

    response = OpenAI(timeout=20, max_retries=0).responses.parse(
        model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        store=False,
        input=f"Report the refund status for fictional order {target}. Tool result: {status or 'unavailable'}. Use unknown when unavailable.",
        text_format=Draft,
    )
    if not response.output_parsed:
        raise ValueError("No structured response")
    return CANON.get(response.output_parsed.status, "Unknown")


def build(detector, delay=0.15):
    def execute(s):
        case = s["case"]
        first = s["attempts"] == 0
        target = s["target"]
        tool = "shipping" if first and case == "Wrong tool" else "refund"
        order = "67890" if first and case == "Wrong order" else target
        blocked = (
            tool != "refund"
            or order != target
            or (first and case == "Missing evidence")
        )
        timeout = case == "Persistent timeout" or (
            case == "Temporary timeout" and first
        )
        count = 0 if blocked else 3 if first and case == "Repeated lookup" else 1
        # The third identical read triggers the loop guard. No more calls after it.
        reads = []
        for _ in range(count):
            reads.append("" if timeout else DB[order])
        evidence = reads[-1] if reads else ""
        http = 0 if blocked else 504 if timeout else 200
        draft = CANON.get(evidence, CANON["paid"])
        if s["live"]:
            draft = live_draft(target, evidence)
        if first and case == "False success":
            draft = CANON["paid"]
        if first and s.get("custom"):
            draft = s["custom"]
        event = dict(
            target=target,
            order=order,
            tool=tool,
            http=http,
            evidence=evidence,
            latency_ms=0 if blocked else 5200 if timeout else 120,
            repeats=count,
            draft=draft,
        )
        return dict(
            event=event, calls=s["calls"] + count, trail=s["trail"] + ["Execute"]
        )

    def classify(s):
        e = s["event"]
        label, prob = detector.predict(e)
        baseline = rules(e)
        # Enforce observed access, transport, loop and missing-evidence constraints.
        hard = baseline if baseline not in ("Normal", "Contradiction") else None
        reason = hard or label
        if hard in ("Wrong tool", "Wrong order", "Missing evidence"):
            action = "lookup"
        elif hard == "Tool failure":
            action = "retry" if s["retries"] < 2 else "review"
        elif hard == "Loop":
            action = "rebuild"
        elif prob < 0.65:
            action = "review"
            reason = "Low model score"
        elif label == "Contradiction":
            action = "rebuild"
        elif label == "Normal":
            action = "verify"
        else:
            action = "review"
        if s["attempts"] >= 3 and action != "verify":
            action = "review"
        stage = {
            "Wrong tool": "Tool selection",
            "Wrong order": "Argument check",
            "Tool failure": "Tool execution",
            "Loop": "Third identical read",
            "Missing evidence": "Evidence check",
            "Contradiction": "Draft check",
            "Low model score": "Classification",
            "Normal": "No issue",
        }[reason]
        row = dict(
            stage=stage,
            **e,
            prediction=label,
            score=prob,
            baseline=baseline,
            reason=reason,
            route=action,
        )
        return dict(
            events=s["events"] + [row],
            action=action,
            reason=reason,
            trail=s["trail"] + ["Classify"],
        )

    def retry(s):
        time.sleep(delay * 2 ** s["retries"])
        return dict(
            attempts=s["attempts"] + 1,
            retries=s["retries"] + 1,
            trail=s["trail"] + ["Retry"],
        )

    def lookup(s):
        return dict(attempts=s["attempts"] + 1, trail=s["trail"] + ["Correct lookup"])

    def rebuild(s):
        e = s["event"].copy()
        e["draft"] = CANON.get(e["evidence"], "")
        return dict(event=e, attempts=s["attempts"] + 1, trail=s["trail"] + ["Rebuild"])

    def verify(s):
        ok = verified(s["event"])
        return dict(
            reason=s["reason"] if ok else "Unverified wording",
            response=s["event"]["draft"] if ok else "",
            outcome="Verified" if ok else "Review",
            action="done" if ok else "review",
            trail=s["trail"] + ["Verify" if ok else "Verification failed"],
        )

    def review(s):
        choice = interrupt({"reason": s["reason"], "target": s["target"]})
        # A human can close unresolved, never approve an unverified draft.
        if choice != "close":
            raise ValueError("Expected close")
        return dict(
            outcome="Closed unresolved",
            response="",
            trail=s["trail"] + ["Closed by reviewer"],
        )

    graph = StateGraph(State)
    for fn in [execute, classify, retry, lookup, rebuild, verify, review]:
        graph.add_node(fn.__name__, fn)
    for src, dst in [
        (START, "execute"),
        ("execute", "classify"),
        ("retry", "execute"),
        ("lookup", "execute"),
        ("rebuild", "verify"),
        ("review", END),
    ]:
        graph.add_edge(src, dst)
    graph.add_conditional_edges(
        "classify",
        lambda s: s["action"],
        {k: k for k in ["retry", "lookup", "rebuild", "review", "verify"]},
    )
    graph.add_conditional_edges(
        "verify", lambda s: s["action"], {"done": END, "review": "review"}
    )
    return graph.compile(checkpointer=InMemorySaver())


def run(graph, case, live=False, custom=""):
    if case not in CASES:
        raise ValueError(case)
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state = dict(
        custom=custom,
        case=case,
        target="67890" if case == "Correct paid" else "12345",
        live=live,
        attempts=0,
        retries=0,
        events=[],
        trail=[],
        calls=0,
        outcome="Review",
        response="",
    )
    graph.invoke(state, config)
    return graph.get_state(config).values, config


def close(graph, config):
    return graph.invoke(Command(resume="close"), config)


if __name__ == "__main__":
    import json

    from detector import Detector

    g = build(Detector())
    rows = [run(g, c)[0] for c in CASES]
    for r in rows:
        print(r["case"], r["outcome"], r["trail"])
    with open("demo.json", "w") as f:
        json.dump(rows, f, indent=2)
