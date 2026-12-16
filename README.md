# viztable — SCA2027 branch

> This branch accompanies the SupercomputingAsia 2027 paper *Resource-Aware
> Execution Routing for LLM-Assisted Analysis of Scientific Tables*. It contains
> the dashboard, the benchmark harness (`benchmark/`), and the locally served
> LLM providers used in the study.

An interactive data visualisation dashboard for Jupyter and Voila, built with
ipyvuetify, ipywidgets, and multiple plotting backends (matplotlib, seaborn,
hvplot).

## Features

- **Data Table** — sortable, filterable view of any CSV, shared as the source
  of truth for all panels
- **Plot panel** — matplotlib / seaborn / hvplot backends with faceting
- **LLM analysis engines** — answer natural-language questions about the loaded
  data via `direct` (in-context reading), `compute` (schema-validated JSON
  query plan executed in polars), or `auto` (per-question routing between the
  two), with an optional external `dfagent`
- **Assist** — schema-only LLM suggestions for table operations and plots

## Installation

```bash
pip install -e .            # core (matplotlib + seaborn)
pip install -e ".[hvplot]"  # interactive hvplot backend
```

## Quick start

```python
from viztable import VizTableDashboard
from viztable.llm import get_llm

dashboard = VizTableDashboard(
    default_csv_path='mydata.csv',  # any CSV on disk — no sample data is bundled
    llm=get_llm(),                  # enables the LLM analysis engines
    query_mode='auto',              # 'auto' | 'compute' | 'direct'
)
dashboard.display()
```

## LLM providers

`viztable.llm.get_llm()` connects to a locally served `llama.cpp` server and
auto-detects the loaded model. Three providers: `locallm` (default, stdlib
only), `llamacpp` (LangChain), and `litellm`. Configuration via
`LOCALLM_API_BASE` / `LOCALLM_HOST` / `LOCALLM_PORT` / `LOCALLM_MODEL` /
`LOCALLM_TEMPERATURE` / `LOCALLM_MAX_TOKENS`; a missing server fails fast with
`ConnectionError`.

## Benchmarks

`benchmark/` contains the harness that produces the results in the SCA2027
paper: the main benchmark (three scientific tables × three served-model
configurations with engine-blind LLM grading), the out-of-domain suites
(WikiTableQuestions, TableBench), and the 764-million-row GHCNd full-scale
study output. Data locations are configured with `VIZTABLE_DATA_ROOT` and
`GHCND_DATA_ROOT`.

## Requirements

Python ≥ 3.10; pandas, polars, matplotlib, seaborn. Optional: hvplot
(interactive backend), langchain-core + langgraph (`dfagent`).

## License

MIT
