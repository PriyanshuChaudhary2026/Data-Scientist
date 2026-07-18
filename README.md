# Data Scientist — Multi-Agent Pipeline

A LangGraph-wired pipeline: **Discovery Agent -> Preprocessing Agent -> (optional) LLM summary**.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This runs the compiled graph (`agents/graph.py`) end-to-end on
`data/customer_churn_dataset-training-master.csv` and prints the schema,
profile, ML task detection, and preprocessing report as JSON, plus the
final cleaned dataframe shape.

## How it's wired

- `agents/discovery/` — loads the dataset, analyzes schema, profiles the
  data (missing values, duplicates, identifier/datetime/high-cardinality
  columns), and detects the ML task.
- `agents/preprocessing/` — six cleaners (duplicates, identifiers,
  invalid values, missing values, datatypes, datetime) run in a fixed,
  documented order.
- `agents/graph.py` — a LangGraph `StateGraph` with three nodes:
  `discovery -> preprocessing -> (optional) summarize`. Built with
  `build_graph()`; run once via `run_pipeline_graph(...)`.
- `agents/pipeline.py` — a plain (non-graph) orchestrator doing the same
  two-agent handoff, if you'd rather not depend on LangGraph.

**Discovery's output is reused, not recomputed.** The Preprocessing Agent
is handed Discovery's `DataProfilingResult` (identifier columns, datetime
columns, high-cardinality columns). The identifier and datetime cleaners
use that list directly instead of re-scanning the dataset, and the
datatype cleaner skips columns Discovery already flagged as high
cardinality / free text. Each cleaner still falls back to its own
from-scratch heuristic if no Discovery report is supplied (e.g. running
`PreprocessingAgent` standalone).

## Optional: LLM summary via local Ollama + Mistral

The pipeline can optionally generate a plain-language summary of the
preprocessing report using a local [Ollama](https://ollama.com) server
running the `mistral` model:

```bash
ollama pull mistral
ollama serve
```

Then in `main.py`, set:

```python
USE_LLM_SUMMARY = True
```

The LLM only ever sees the serialized JSON `PreprocessingResult` — never
the raw or cleaned dataframe. If Ollama isn't reachable, the graph still
completes normally; the reason is recorded in the final state's
`errors` list and `llm_summary` is left as `None`. Nothing about the
deterministic pipeline depends on the LLM layer being available.

Provider selection goes through a small registry
(`agents/llm/registry.py`), so adding another provider later (a hosted
Mistral API, a different local model, etc.) means adding one entry there
— callers never construct a provider class directly.

## Project layout

```
agents/
  discovery/          # DiscoveryAgent: load, analyze schema, profile, detect ML task
  preprocessing/       # PreprocessingAgent: 6 cleaners run in a fixed order
  llm/                 # LLM provider registry + Ollama Mistral provider + summarizer
  pipeline.py          # plain orchestrator (Discovery -> Preprocessing)
  graph.py             # LangGraph orchestrator (Discovery -> Preprocessing -> Summary)
data/
main.py
requirements.txt
```
