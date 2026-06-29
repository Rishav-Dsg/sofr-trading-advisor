# SOFR Trading Intelligence Platform

> **Agentic AI platform for autonomous SOFR futures analysis** — multi-agent LLM system that analyses Federal Reserve communications, constructs yield curves, monitors risk, and generates STIR trading strategies.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        LangGraph Orchestrator                    │
│                                                                  │
│  ┌─────────────┐   ┌──────────────────┐   ┌──────────────────┐  │
│  │ MacroAgent  │──▶│MarketStructure   │──▶│   RiskAgent      │  │
│  │             │   │Agent             │   │                  │  │
│  │ RAG over    │   │ Yield curve      │   │ DV01 ladder      │  │
│  │ Fed minutes │   │ Z-score signals  │   │ Vol monitoring   │  │
│  │ & speeches  │   │ Forward rates    │   │ Scenario sim.    │  │
│  └─────────────┘   └──────────────────┘   └──────────────────┘  │
│         │                  │                       │             │
│         └──────────────────┴───────────────────────┘            │
│                                    │                             │
│                          ┌─────────▼────────┐                   │
│                          │  StrategyAgent   │                   │
│                          │                  │                   │
│                          │ Ranked trading   │                   │
│                          │ strategies with  │                   │
│                          │ confidence scores│                   │
│                          └──────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
         │                                        │
  ┌──────▼──────┐                        ┌───────▼───────┐
  │  Streamlit  │                        │  FastAPI      │
  │  Dashboard  │                        │  REST API     │
  └─────────────┘                        └───────────────┘

Data Layer:
  FRED API ──▶ SOFRCurveBuilder ──▶ Nelson-Siegel / Cubic Spline OIS Curve
  yfinance ──▶ SR3 Futures data
  Fed.gov  ──▶ FOMC Minutes / Speeches ──▶ ChromaDB (TF-IDF RAG)
```

---

## Features

| Module | What it does |
|--------|-------------|
| **SOFR OIS Curve** | Nelson-Siegel + cubic spline bootstrap from FRED data. Discount factors, forward rates, DV01, parallel/butterfly shocks |
| **RAG Pipeline** | Scrapes FOMC minutes & Fed speeches → chunks → ChromaDB vector store → semantic retrieval |
| **MacroAgent** | Tool-using Claude agent: queries RAG, calls FOMC calendar, produces rate outlook + cut probabilities |
| **MarketStructureAgent** | Curve regime classification, rolling z-scores, `CurveSignal` generation with statistical thresholds |
| **RiskAgent** | DV01 ladder, MOVE vol proxy, scenario P&L across ±50/25/10bp shocks, risk limit checking |
| **StrategyAgent** | Synthesises all upstream outputs → ranked `TradingStrategy` objects with macro alignment check |
| **LangGraph Graph** | Stateful sequential pipeline: macro → market → risk → strategy, shared `PlatformState` |
| **Streamlit Dashboard** | Dark-mode UI with yield curve chart, z-score heatmap, DV01 ladder, scenario bars, strategy cards |
| **FastAPI Backend** | REST API for programmatic access — `/analyze`, `/curve`, `/health` |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/yourname/sofr-trading-intelligence
cd sofr-trading-intelligence
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env`:
```
ANTHROPIC_API_KEY=sk-ant-...        # Required — get at console.anthropic.com
FRED_API_KEY=your_fred_key          # Optional — free at fred.stlouisfed.org
```

### 3. Run setup check

```bash
python run.py setup
```

### 4. Launch the dashboard

```bash
python run.py dashboard
# → http://localhost:8501
```

### 5. Or run the pipeline in terminal

```bash
python run.py pipeline
```

---

## Usage

### Streamlit Dashboard

```bash
python run.py dashboard
```

- Enter API keys in the sidebar
- Click **Run Analysis** to fire the full 4-agent pipeline
- Preview mode shows realistic synthetic data without any API call

### FastAPI Backend

```bash
python run.py api
# → http://localhost:8000/docs
```

```bash
# Full pipeline
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"query": "auto"}'

# Current SOFR curve
curl http://localhost:8000/curve

# Single agent
curl -X POST http://localhost:8000/analyze/agent \
  -H "Content-Type: application/json" \
  -d '{"agent": "macro"}'
```

### Python API

```python
from agents.orchestrator import build_orchestrator

orch = build_orchestrator(
    api_key="sk-ant-...",
    fred_api_key="your_fred_key",   # optional
    use_real_data=True,
)

result = orch.run(query="auto")

# Access outputs
macro    = result["macro_context"]
curve    = result["curve_analysis"]
risk     = result["risk_report"]
strategy = result["strategy_output"]

print(f"Rate outlook:  {macro.rate_outlook.value}")
print(f"Cuts in 2025:  {macro.cuts_expected_2025}")
print(f"Curve regime:  {curve.curve_regime}")
print(f"Net DV01:      ${risk.net_dv01:,.0f}/bp")
print(f"\nTop strategy:  {strategy.top_strategy.name}")
print(f"Instruments:   {strategy.top_strategy.instruments}")
print(f"Confidence:    {strategy.top_strategy.confidence:.0%}")
```

### Run a custom query

```python
result = orch.run(query="What is the market pricing for June 2025 FOMC?")
```

### Use data layer standalone

```python
from data.ingestion import FREDIngestion
from data.curve import SOFRCurveBuilder, CurveAnalytics
from config import FRED_SERIES

# Fetch SOFR data
fred = FREDIngestion(api_key="your_key")
df   = fred.fetch_multiple(FRED_SERIES, start="2023-01-01")

# Build yield curve
curve     = SOFRCurveBuilder().build(df)
analytics = CurveAnalytics()

# Key analytics
print(curve.rate_at(2.0) * 100)          # 2-year SOFR OIS rate
print(curve.dv01(2.0, 10_000_000))       # DV01 for $10M notional
print(analytics.key_spreads(curve))      # key spread levels
print(curve.apply_shock(25, "parallel")) # shocked curve
```

---

## Project Structure

```
sofr_platform/
│
├── config.py                    # FRED series IDs, futures tickers, env config
├── run.py                       # Unified launcher (dashboard/api/pipeline/test)
├── requirements.txt
├── .env.example
│
├── data/
│   ├── ingestion/
│   │   ├── fred_ingestion.py    # FRED API client + CSV caching
│   │   └── futures_ingestion.py # SR3 futures via yfinance + synthetic fallback
│   └── curve/
│       ├── curve_builder.py     # SOFRCurve, CurvePoint, SOFRCurveBuilder
│       │                        # Nelson-Siegel + cubic spline fitting
│       │                        # Discount factors, forward rates, DV01, shocks
│       └── curve_analytics.py   # Spreads, z-scores, forward grids, scenario P&L
│
├── rag/
│   ├── scrapers.py              # FOMC minutes + Fed speech scrapers (+ synthetic)
│   ├── chunker.py               # Sentence-aware overlapping chunker
│   └── vector_store.py          # ChromaDB + TF-IDF embeddings, date/source filters
│
├── agents/
│   ├── state.py                 # PlatformState, MacroContext, CurveAnalysisOutput,
│   │                            # RiskReport, StrategyOutput, TradingStrategy
│   ├── base_agent.py            # Claude API, tool-use loop, retry logic
│   ├── macro_agent.py           # RAG → rate outlook + cut probabilities
│   ├── market_structure_agent.py# Curve regime, z-score signals
│   ├── risk_agent.py            # DV01, vol, scenario simulation, limits
│   ├── strategy_agent.py        # Final synthesis → ranked strategies
│   └── orchestrator.py          # LangGraph graph + build_orchestrator() factory
│
├── api/
│   └── main.py                  # FastAPI: /analyze, /curve, /health
│
├── dashboard/
│   └── app.py                   # Streamlit dashboard
│
├── notebooks/
│   └── phase1_quickstart.py     # Data layer walkthrough
│
└── tests/
    ├── test_data_layer.py        # 24 unit tests — curve, analytics, futures
    ├── test_agents.py            # 36 unit tests — agents, state, orchestrator
    └── test_integration.py       # 24 integration tests — Phase 1+2+3 wired
```

---

## Testing

```bash
# All tests (84 total, no API key needed)
python run.py test

# Or directly
pytest tests/ -v

# Specific suite
pytest tests/test_data_layer.py -v    # Phase 1: curve & analytics
pytest tests/test_agents.py -v        # Phase 3: agent logic
pytest tests/test_integration.py -v   # End-to-end integration
```

All 84 tests pass with zero API keys — Claude calls are mocked.

---

## Data Sources

| Source | What | Key |
|--------|------|-----|
| FRED (St. Louis Fed) | SOFR spot, term rates, Treasury yields, macro | Free — [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) |
| federalreserve.gov | FOMC minutes, Fed speeches | None (public) |
| CME via yfinance | SR3 futures OHLCV | None (delayed) |
| Anthropic | Claude claude-sonnet-4 LLM | [console.anthropic.com](https://console.anthropic.com) |

The platform works fully offline with synthetic data — all scrapers and
data fetchers have realistic fallbacks that produce the same schema.

---

## Design Decisions

**Why LangGraph?** Stateful agent graphs let each agent read upstream outputs before producing its own. The `StrategyAgent` needs the macro outlook, curve signals, AND risk report simultaneously — this is natural in LangGraph's shared state model, impossible in a simple chain.

**Why TF-IDF over dense embeddings?** Fed/SOFR text has precise, low-ambiguity vocabulary. TF-IDF with a finance-seeded corpus achieves competitive retrieval quality without the latency or cost of API-based embeddings. The `EmbeddingFunction` interface makes it a one-line swap to OpenAI or Cohere embeddings.

**Why synthetic fallbacks everywhere?** The platform is designed to be fully runnable without any external API. Every data source — FRED, yfinance, federalreserve.gov, and Claude — has a realistic synthetic fallback at the same interface. This makes development, testing, and demos independent of network availability.

**Why Nelson-Siegel + cubic spline?** Nelson-Siegel gives an economically interpretable parametric fit (level β₀, slope β₁, curvature β₂) useful for comparing across dates. Cubic spline is more flexible for intraday fitting. Both are exposed via the same `SOFRCurve` interface.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Claude claude-sonnet-4 (Anthropic) |
| Agent orchestration | LangGraph |
| Vector store | ChromaDB |
| Embeddings | TF-IDF (scikit-learn) — swap-in for dense models |
| Curve fitting | SciPy (cubic spline, Nelson-Siegel via L-BFGS-B) |
| Market data | FRED API, yfinance |
| Dashboard | Streamlit + Plotly |
| API | FastAPI + Uvicorn |
| Testing | pytest (84 tests, mocked LLM) |
