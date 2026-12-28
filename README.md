# AgentSentinel | Agent failure detection and recovery

A refund simulator with a seven-class XGBoost detector, local MiniLM embeddings, a checkpointed LangGraph workflow and a Streamlit dashboard. All orders are fictional.

## Architecture

AgentSentinel is an AI agent monitoring and autonomous recovery system that uses LangGraph, MiniLM and XGBoost to detect execution failures, identify inconsistencies and trigger targeted recovery strategies. It verifies corrected responses and escalates unresolved cases for human intervention, improving the reliability of AI-driven workflows.

<img width="1756" height="2296" alt="image" src="https://github.com/user-attachments/assets/6bc1a4ba-9323-4307-9adb-746e25c03f9a" />


## Start on a Mac

Run these commands to get started:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Once dependencies are installed, the default workflow runs locally without downloads or credentials. Stop with Control+C. For a later session activate the environment again and run the last command.

## Three-minute demo

1. Inspect **False success**. The agent claims a pending refund was paid. The classifier flags a contradiction. The graph rebuilds the response from evidence without another lookup.
2. Run **Wrong order**. The system blocks access to the unrelated record, then reads the requested record. For **Temporary timeout**, inspect the retry path.
3. Run **Persistent timeout**. After three total attempts, LangGraph pauses. Choose **Close as unresolved** to resume the saved thread without publishing a draft. Export the results before starting another run.
4. Open **Try a draft**, choose pending, enter “Your refund has been paid.” and test recovery. Try a paraphrase to explore false positives and false negatives. Use fictional text only.
5. Open **Model evaluation** for metrics, including failures. The offline example set is deliberately small and easy to inspect.

## Implementation

- workflow.py builds a StateGraph. Each run has its own thread ID. InMemorySaver preserves state within the active run. Starting a new batch replaces the previous graph. Restarting the app clears it. The retry and corrected lookup routes revisit execution with state retained. Rebuilding skips the tool entirely. Human review uses interrupt and Command to resume.
- The three strategies are bounded exponential retry (150 and 300 ms), corrected lookup, and answer reconstruction. Tool errors, missing evidence, three identical reads, and invalid requests override predictions. Otherwise a score under 0.65 triggers review. The threshold is heuristic. Release requires the correct order, refund tool, HTTP 200, a known record and exact approved wording. Valid paraphrases can be blocked. The stage label identifies an observed violation, not a proven causal explanation.
- detector.py pools and normalizes MiniLM token vectors for the draft and four reference sentences. XGBoost receives similarity summaries, evidence alignment, status code, simulated latency, repetition count, tool and ID matches, and evidence presence. The baseline combines the same structural rules with simple keywords. Scores are uncalibrated.
- train.py generates 7,000 labeled single-attempt examples across 20 wording families using seed 42. The 14/3/3 split separates wording families, while fault mechanisms repeat. Labels and scenario names are excluded from model inputs. Wording diversity is limited and many examples differ only in telemetry. This is a synthetic exercise, not a production benchmark.
- On 1,050 test examples macro F1 was 0.9064 for ML and 0.8929 for rules. On validation the scores were 0.9265 and 0.9510. Five structural classes were easy to separate. Only 93 of 150 contradictions were detected on the test split. The independent release gate is essential.
- The nine scripted demonstrations are separate from the classifier evaluation. Six of seven flagged examples recovered and two clean controls passed. The unresolved timeout did not release an answer. The repeated lookups are simulated as a batch of three identical reads.

## Reproduce

```bash
python -m unittest -v
python workflow.py
python train.py
```

The second command writes demo.json. The last regenerates traces.jsonl.gz, classifier.json and metrics.json. Restart the dashboard to reload a newly trained model. Minor numerical variation is possible.

## Optional live drafts

Set OPENAI_API_KEY in your shell before launching Streamlit. Optionally set OPENAI_MODEL to a Responses API model supporting structured output. The default is gpt-4.1-mini. Select the checkbox and run a single case. Each execution attempt requests a status from the model and renders it with approved wording. Only the fictional order ID and simulated status are sent. The tool selection and injected faults remain scripted, including the forced incorrect draft in False success. API charges may apply. Live provider behavior was tested with a stub only.

## Included model

The unmodified tokenizer.json and onnx/model_quint8_avx2.onnx are from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) under Apache 2.0. See assets/LICENSE.txt. The quantized ONNX model is used for CPU inference.
