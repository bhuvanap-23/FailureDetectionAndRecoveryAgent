import json
import os

import pandas as pd
import streamlit as st

from detector import LABELS, ROOT, Detector, rules, verified
from workflow import CASES, build, close, run

st.set_page_config(page_title="TraceCheck • Agent reliability", layout="wide")
st.markdown(
    """<style>.block-container{max-width:1160px;padding-top:3rem}
[data-testid="stMetricValue"]{font-size:1.8rem;font-weight:650}
h1{letter-spacing:-.04em} h3{letter-spacing:-.02em}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load():
    return Detector()


d = load()
ss = st.session_state


def execute(cases, live=False):
    g = build(d)
    results = {case: run(g, case, live) for case in cases}
    ss.graph = g
    ss.results = results
    ss.live_run = live
    ss.selected = cases[0]


if "results" not in ss:
    execute(CASES)
st.caption("TRACECHECK   /   REFUND SUPPORT      •      READ-ONLY SANDBOX")
st.title("Agent reliability lab")
st.write(
    "Follow a refund request from the first draft to a verified answer or a human review."
)
lab, bench, custom = st.tabs(["Execution monitor", "Model evaluation", "Try a draft"])
with lab:
    a, b, c = st.columns([2, 1, 1])
    case = a.selectbox("Scenario", CASES)
    live = st.checkbox(
        "Use OpenAI for the selected draft",
        disabled=not os.getenv("OPENAI_API_KEY"),
        help="Requires OPENAI_API_KEY. Sends fictional order information. API charges may apply. Faults remain simulated.",
    )
    if b.button("Run selected", type="primary", width="stretch"):
        try:
            execute([case], live)
        except Exception as e:
            st.error(
                f"Run failed ({type(e).__name__}). Check API access. Previous results retained."
            )
    if c.button("Run all offline", width="stretch"):
        execute(CASES)
    rows = [pair[0] for pair in ss.results.values()]
    st.caption(
        "Latest run · "
        + (
            "Live model draft with injected faults"
            if ss.live_run
            else "Scripted agent with local ML inference"
        )
    )
    flagged = [r for r in rows if r["events"][0]["reason"] != "Normal"]
    ok = lambda r: r["outcome"] == "Verified"
    data = [
        ("Verified", f"{sum(map(ok, rows))} / {len(rows)}"),
        ("Recovered", f"{sum(map(ok, flagged))} / {len(flagged)}" if flagged else "—"),
        ("Awaiting review", sum(r["outcome"] == "Review" for r in rows)),
        ("Tool reads", sum(r["calls"] for r in rows)),
    ]
    for col, (name, val) in zip(st.columns(4), data):
        col.metric(name, val, border=True)
    st.caption("Recovered counts flagged cases that ended with a verified answer.")
    name = st.selectbox(
        "Inspect a completed or paused run", list(ss.results), key="selected"
    )
    row, config = ss.results[name]
    first = row["events"][0]
    st.subheader("Where is my refund for order #" + row["target"] + "?")
    left, right = st.columns(2)
    with left.container(border=True):
        st.caption("01   /   INITIAL DRAFT")
        st.write(first["draft"])
        st.write(
            "**"
            + first["prediction"]
            + "** · model score "
            + format(first["score"], ".1%")
        )
        st.caption(
            first["stage"] + " · Evidence: " + (first["evidence"] or "Unavailable")
        )
    with right.container(border=True):
        st.caption("02   /   FINAL DECISION")
        if ok(row):
            st.success(row["response"])
        else:
            st.warning(row["outcome"] + " · No answer released")
            st.caption(row["reason"])
        st.caption(" → ".join(row["trail"]))
    if row["outcome"] == "Review":
        if st.button("Close as unresolved"):
            ss.results[name] = (close(ss.graph, config), config)
            st.rerun()
    st.markdown("#### Decision trace")
    for i, e in enumerate(row["events"], 1):
        with st.expander(
            f"Attempt {i}  ·  {e['reason']}  →  {e['route'].capitalize()}",
            expanded=i == 1,
        ):
            st.write(
                f"Requested **{e['target']}** · Proposed **{e['tool']}({e['order']})** · "
                + (
                    f"HTTP {e['http']} · {e['latency_ms']} ms simulated"
                    if e["http"]
                    else "No tool access"
                )
            )
            st.write(
                f"ML prediction **{e['prediction']}** ({e['score']:.1%}) · Rules **{e['baseline']}** · Reads **{e['repeats']}**"
            )
            st.caption(
                f"Evidence · {e['evidence'] or 'None'}   /   Draft · {e['draft']}"
            )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Case": r["case"],
                    "First finding": r["events"][0]["reason"],
                    "Reads": r["calls"],
                    "Retries": r["retries"],
                    "Outcome": r["outcome"],
                }
                for r in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Export traces",
        json.dumps(rows, indent=2),
        "tracecheck.json",
        "application/json",
    )
with bench:
    metrics = json.loads((ROOT / "metrics.json").read_text())
    st.subheader("Generalization to unseen wording")
    st.write(
        "7,000 synthetic examples · 20 wording families · Each family belongs to one split. The same fault mechanisms appear in all splits."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Split": k,
                    "Examples": v["count"],
                    "ML macro F1": round(v["model"]["macro_f1"], 4),
                    "Rules macro F1": round(v["rules"]["macro_f1"], 4),
                }
                for k, v in metrics.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "These are classifier results on synthetic examples, separate from the nine workflow demos. Scores are uncalibrated."
    )
    method = st.radio("Test breakdown", ["model", "rules"], horizontal=True)
    m = metrics["test"][method]
    st.dataframe(pd.DataFrame(m["classes"]).T.round(3), width="stretch")
    st.markdown(
        "**Confusion matrix** · Rows are actual classes and columns are predictions."
    )
    st.dataframe(
        pd.DataFrame(m["matrix"], index=LABELS, columns=LABELS), width="stretch"
    )
with custom:
    st.subheader("Can the model catch a misleading answer?")
    evidence = st.radio("Verified refund record", ["pending", "paid"], horizontal=True)
    text = st.text_input(
        "Agent draft", "The money has been returned to your account.", max_chars=300
    )
    if text.strip():
        event = dict(
            tool="refund",
            order="12345",
            target="12345",
            http=200,
            latency_ms=120,
            repeats=1,
            evidence=evidence,
            draft=text,
        )
        label, score = d.predict(event)
        st.write(f"**MiniLM + XGBoost** · {label} ({score:.1%})")
        st.write("**Keyword rules** · " + rules(event))
        st.info(
            "Exact wording verified."
            if verified(event)
            else "Release blocked. The final check only accepts the approved wording for the recorded status."
        )
        st.caption(
            "Local inference only. Try changing the draft, then run the full check."
        )
        if st.button("Test recovery on this draft"):
            case_name = "Correct paid" if evidence == "paid" else "Correct pending"
            trial, _ = run(build(d), case_name, custom=text)
            st.write(" → ".join(trial["trail"]))
            if trial["response"]:
                st.success(trial["response"])
            else:
                st.warning("Human review required · " + trial["reason"])
