"""
SOFR Trading Intelligence Platform — FastAPI Backend
=====================================================
Exposes the multi-agent pipeline as a REST API.

Run with:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    POST /analyze          — run full pipeline
    POST /analyze/agent    — run single agent
    GET  /curve            — current SOFR curve data
    GET  /health           — health check
    GET  /docs             — auto-generated Swagger UI
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SOFR Trading Intelligence API",
    description="Multi-agent AI platform for SOFR futures analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic models ───────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    query: str = Field(default="auto", description="Natural language query or 'auto'")
    run_date: Optional[str] = Field(default=None, description="Override date (YYYY-MM-DD)")
    use_live_data: bool = Field(default=False, description="Fetch live FRED data")

class AgentRequest(BaseModel):
    agent: str = Field(description="Agent name: macro | market | risk | strategy")
    query: str = Field(default="auto")

class CurveResponse(BaseModel):
    date: str
    rates: dict[str, float]
    spreads: dict[str, float]
    regime: str

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    backend: str 
    anthropic_key_set: bool
    fred_key_set: bool


# ── Dependency: build orchestrator once ───────────────────────────

_orchestrator_cache = {}

def get_orchestrator(use_live: bool = False):
    global _orchestrator_cache

    backend = os.getenv("LLM_BACKEND", "anthropic").lower()
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    fred_key = os.getenv("FRED_API_KEY", "")

    if backend == "anthropic" and not api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                "LLM_BACKEND=anthropic but ANTHROPIC_API_KEY not set. "
                "Set ANTHROPIC_API_KEY or use LLM_BACKEND=ollama."
            ),
        )

    cache_key = f"{backend}_{use_live}"

    if cache_key not in _orchestrator_cache:
        logger.info("Building orchestrator: %s", cache_key)

        from agents.orchestrator import build_orchestrator

        _orchestrator_cache[cache_key] = build_orchestrator(
            api_key=api_key,
            fred_api_key=fred_key,
            use_real_data=use_live and bool(fred_key),
            backend=backend,
        )

    return _orchestrator_cache[cache_key]


# ── Routes ────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    backend = os.getenv("LLM_BACKEND", "anthropic").lower()
    return HealthResponse(
        status="ok",
        timestamp=datetime.now().isoformat(),
        backend=backend,
        anthropic_key_set=bool(os.getenv("ANTHROPIC_API_KEY")) if backend == "anthropic" else True,
        fred_key_set=bool(os.getenv("FRED_API_KEY")),
    )


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """
    Run the full 4-agent pipeline and return all outputs.
    Typical latency: 30-90 seconds depending on model speed.
    """
    try:
        orch   = get_orchestrator(use_live=req.use_live_data)
        
        start = datetime.now()

        result = orch.run(
            query=req.query,
            run_date=req.run_date,
        )
        response = _serialize_state(result)
        response["execution_time_seconds"] = round(
            (datetime.now() - start).total_seconds(),
            2,
        )
        return response

    except Exception as exc:
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/analyze/agent")
def analyze_single_agent(req: AgentRequest):
    """Run a single agent in isolation (useful for debugging)."""
    valid = {"macro", "market", "risk", "strategy"}
    if req.agent not in valid:
        raise HTTPException(status_code=400, detail=f"agent must be one of {valid}")
    try:
        orch   = get_orchestrator()
        result = orch.run_single_agent(req.agent)
        return _serialize_state(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/curve", response_model=CurveResponse)
def get_curve():
    """Return current SOFR OIS curve data (synthetic if no FRED key)."""
    fred_key = os.getenv("FRED_API_KEY", "")
    if fred_key:
        try:
            from data.ingestion import FREDIngestion
            from data.curve import SOFRCurveBuilder, CurveAnalytics
            from config import FRED_SERIES

            fred   = FREDIngestion(api_key=fred_key)
            df     = fred.fetch_multiple(
                {k: v for k, v in FRED_SERIES.items()
                 if k in ["sofr","t_3m","t_1y","t_2y","t_5y","t_10y"]},
                start="2023-01-01",
            )
            curve  = SOFRCurveBuilder().build(df)
            analytics = CurveAnalytics()
            spreads   = analytics.key_spreads(curve)
            slope     = analytics.curve_slope(curve)
            rates = {
                label: round(curve.rate_at(t) * 100, 4)
                for label, t in [("3m",0.25),("1y",1.0),("2y",2.0),("5y",5.0)]
            }
            return CurveResponse(
                date=curve.date, rates=rates,
                spreads=spreads, regime=slope["regime"],
            )
        except Exception as exc:
            logger.warning("Live curve failed: %s", exc)

    # Synthetic fallback
    return CurveResponse(
        date=datetime.today().strftime("%Y-%m-%d"),
        rates={"3m": 5.31, "1y": 4.97, "2y": 4.72, "5y": 4.48},
        spreads={"3m2y": -59.0, "2s5s": -24.0, "2s10s": -32.0},
        regime="flat/slightly inverted",
    )


# ── Serialisation helper ──────────────────────────────────────────

def _serialize_state(state) -> dict:
    """Convert PlatformState (with dataclass values) to JSON-safe dict."""
    out = {
        "run_date":       state.get("run_date"),
        "generated_at":   datetime.now().isoformat(),
        "agent_statuses": {k: str(v) for k, v in state.get("agent_statuses", {}).items()},
        "messages":       state.get("messages", []),
        "errors":         state.get("errors", []),
    }

    mc = state.get("macro_context")
    if mc:
        out["macro_context"] = {
            "rate_outlook":           mc.rate_outlook.value,
            "Expected_easing":        mc.expected_easing_bps,
            "next_move_probability":  mc.next_move_probability,
            "key_themes":             mc.key_themes,
            "relevant_quotes":        mc.relevant_quotes,
            "source_docs":            mc.source_docs,
            "confidence":             mc.confidence,
            "raw_analysis":           mc.raw_analysis,
        }

    ca = state.get("curve_analysis")
    if ca:
        out["curve_analysis"] = {
            "curve_regime":  ca.curve_regime,
            "key_spreads":   ca.key_spreads,
            "zscores":       ca.zscores,
            "forward_rates": ca.forward_rates,
            "raw_analysis":  ca.raw_analysis,
            "signals": [
                {
                    "name":          s.name,
                    "spread_label":  s.spread_label,
                    "current_bps":   s.current_bps,
                    "zscore":        s.zscore,
                    "direction":     s.direction.value,
                    "rationale":     s.rationale,
                    "confidence":    s.confidence,
                }
                for s in ca.signals
            ],
        }

    rr = state.get("risk_report")
    if rr:
        out["risk_report"] = {
            "net_dv01":        rr.net_dv01,
            "dv01_by_tenor":   rr.dv01_by_tenor,
            "vol_regime":      rr.vol_regime,
            "move_index":      rr.move_index,
            "scenario_pnl":    rr.scenario_pnl,
            "risk_flags":      rr.risk_flags,
            "position_sizing": rr.position_sizing,
            "raw_analysis":    rr.raw_analysis,
        }

    so = state.get("strategy_output")
    if so:
        out["strategy_output"] = {
            "market_summary":  so.market_summary,
            "action_required": so.action_required,
            "generated_at":    so.generated_at,
            "strategies": [
                {
                    "name":            s.name,
                    "description":     s.description,
                    "direction":       s.direction.value,
                    "instruments":     s.instruments,
                    "entry_rationale": s.entry_rationale,
                    "risk_rationale":  s.risk_rationale,
                    "dv01_target":     s.dv01_target,
                    "confidence":      s.confidence,
                    "macro_aligned":   s.macro_aligned,
                    "time_horizon":    s.time_horizon,
                }
                for s in so.strategies
            ],
        }

    return out
