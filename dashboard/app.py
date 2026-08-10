"""
SOFR Trading Intelligence Platform — Streamlit Dashboard
=========================================================
Run with:
    streamlit run dashboard/app.py

Requires ANTHROPIC_API_KEY in .env (and optionally FRED_API_KEY).
"""
import sys
import os
from pathlib import Path

# Make sure the project root is on the path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="SOFR Trading Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .block-container { padding-top: 1rem; padding-bottom: 0rem; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d3047;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 8px;
    }
    .metric-label { color: #8b92a5; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; }
    .metric-value { color: #e8eaf2; font-size: 22px; font-weight: 600; font-family: monospace; }
    .metric-delta-up   { color: #4caf7d; font-size: 12px; font-family: monospace; }
    .metric-delta-down { color: #e05c5c; font-size: 12px; font-family: monospace; }

    .agent-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        font-size: 11px;
        font-family: monospace;
        margin-right: 4px;
    }
    .badge-done    { background: #1c3327; color: #4caf7d; }
    .badge-running { background: #2e2710; color: #f5a623; }
    .badge-error   { background: #2e1212; color: #e05c5c; }
    .badge-idle    { background: #1f2131; color: #8b92a5; }

    .strategy-card {
        background: #1a1d27;
        border: 1px solid #2d3047;
        border-left: 3px solid;
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 10px;
    }
    .strat-long    { border-left-color: #4caf7d !important; }
    .strat-short   { border-left-color: #e05c5c !important; }
    .strat-neutral { border-left-color: #f5a623 !important; }

    .rag-card {
        background: #141622;
        border: 1px solid #252839;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 6px;
        font-size: 13px;
    }
    .rag-source { font-size: 10px; text-transform: uppercase; letter-spacing: 1px; color: #5b8dd9; margin-bottom: 4px; font-family: monospace; }

    .log-entry { font-family: monospace; font-size: 12px; color: #8b92a5; line-height: 1.8; }
    .log-entry span { color: #5b8dd9; }

    div[data-testid="stSidebar"] { background-color: #12141f; }
    h1, h2, h3 { color: #e8eaf2 !important; }
    p, li { color: #b0b7c3; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────
if "result" not in st.session_state:
    st.session_state.result = None
if "run_log" not in st.session_state:
    st.session_state.run_log = []
if "synthetic_curve" not in st.session_state:
    st.session_state.synthetic_curve = None


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    backends = ["groq", "ollama", "anthropic"]
    default_backend = os.getenv("LLM_BACKEND", "groq").lower()
    backend = st.radio(
        "LLM Backend",
        backends,
        index=backends.index(default_backend) if default_backend in backends else 0,
        horizontal=True,
        help="Groq is a fast hosted API (needs a free key). Ollama runs locally. Anthropic uses the Claude API.",
    )

    llm_api_key  = ""
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5")
    ollama_url   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    groq_model   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if backend == "anthropic":
        llm_api_key = st.text_input(
            "Anthropic API Key",
            value=os.getenv("ANTHROPIC_API_KEY", ""),
            type="password",
            help="Required to run the agents with Claude",
        )
    elif backend == "groq":
        llm_api_key = st.text_input(
            "Groq API Key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            help="Free key at console.groq.com/keys",
        )
        groq_model = st.text_input("Groq Model", value=groq_model)
    else:
        ollama_url = st.text_input("Ollama URL", value=ollama_url)
        ollama_model = st.text_input("Ollama Model", value=ollama_model)
        st.caption(f"Make sure `ollama serve` is running and you've run `ollama pull {ollama_model}`.")

    fred_key = st.text_input(
        "FRED API Key (optional)",
        value=os.getenv("FRED_API_KEY", ""),
        type="password",
        help="For live SOFR / Treasury data. Free at fred.stlouisfed.org",
    )

    use_live = st.toggle(
        "Use live FRED data",
        value=bool(fred_key),
        disabled=not bool(fred_key),
    )

    st.markdown("---")
    st.markdown("### 🎯 Query Mode")
    query_mode = st.radio(
        "Analysis type",
        ["Auto (full pipeline)", "Custom query"],
        label_visibility="collapsed",
    )
    custom_query = ""
    if query_mode == "Custom query":
        custom_query = st.text_area(
            "Your query",
            placeholder="e.g. 'What is the market pricing for cuts in H2 2025?'",
            height=80,
        )

    st.markdown("---")
    st.markdown("### 📊 Display")
    show_log     = st.checkbox("Show agent log",       value=True)
    show_rag     = st.checkbox("Show RAG context",     value=True)
    show_curve   = st.checkbox("Show yield curve",     value=True)
    show_scenarios = st.checkbox("Show scenario P&L",  value=True)

    st.markdown("---")
    run_disabled = backend in ("anthropic", "groq") and not bool(llm_api_key)
    run_btn = st.button(
        "🚀 Run Analysis",
        type="primary",
        use_container_width=True,
        disabled=run_disabled,
    )
    if run_disabled:
        st.caption(f"⚠️ Enter a {backend.capitalize()} API key to run, or switch backend.")


# ── Header ────────────────────────────────────────────────────────
col_title, col_ts = st.columns([3, 1])
with col_title:
    st.markdown("# 📈 SOFR Trading Intelligence Platform")
    st.caption("Agentic AI · Multi-agent STIR analysis · Jan 2026")
with col_ts:
    st.markdown(f"<br><code style='color:#5b8dd9'>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code>",
                unsafe_allow_html=True)

st.markdown("---")


# ── Run pipeline ──────────────────────────────────────────────────
if run_btn:
    query = custom_query.strip() if query_mode == "Custom query" and custom_query.strip() else "auto"

    if backend == "ollama":
        os.environ["OLLAMA_BASE_URL"] = ollama_url
        os.environ["OLLAMA_MODEL"]    = ollama_model
    elif backend == "groq":
        os.environ["GROQ_MODEL"] = groq_model

    with st.spinner("🤖 Agents running — this takes ~30-90 seconds …"):
        try:
            from agents.orchestrator import build_orchestrator

            progress = st.progress(0, text="Loading Fed documents …")
            orch = build_orchestrator(
                api_key=llm_api_key,
                fred_api_key=fred_key if use_live else "",
                use_real_data=use_live,
                backend=backend,
            )
            progress.progress(20, text="MacroAgent: analysing Fed policy …")

            result = orch.run(query=query)
            st.session_state.result = result
            st.session_state.run_log = result.get("messages", [])
            progress.progress(100, text="Done!")
            st.success("✅ Analysis complete!")

        except Exception as exc:
            st.error(f"❌ Pipeline error: {exc}")
            st.exception(exc)


# ── Helper: build synthetic data for display when no real run ─────
def get_synthetic_state():
    """Return a realistic fake state for UI preview without an API run."""
    from agents.state import (
        PlatformState, MacroContext, RateOutlook,
        CurveAnalysisOutput, CurveSignal, StrategyDirection,
        RiskReport, StrategyOutput, TradingStrategy, AgentStatus,
    )

    state = PlatformState.initial("2025-01-15")

    state["macro_context"] = MacroContext(
        rate_outlook=RateOutlook.BULLISH,
        expected_easing_bps=2.0,
        next_move_probability={"cut": 0.12, "hold": 0.87, "hike": 0.01},
        key_themes=[
            "Labor market normalisation on track",
            "Core PCE declining but above 2% target",
            "Two cuts in 2025 remain base case",
            "QT pace likely to slow in H2 2025",
        ],
        relevant_quotes=[
            "Waller: two cuts in 2025 remain base case barring inflation surprise",
            "Powell: the time has come for policy to adjust",
            "Williams: incoming data will determine pace of normalisation",
        ],
        source_docs=["FOMC Minutes Jan 2025", "Waller speech Jan 15"],
        confidence=0.72,
        raw_analysis=(
            "Fed communications point to a clear easing bias. "
            "The Jan 2025 FOMC minutes confirm two cuts remain the modal forecast "
            "but emphasise data-dependence. Waller's speech reinforces this view. "
            "Markets are pricing ~1.7 cuts for 2025, slightly below the Fed's own guidance."
        ),
    )

    state["curve_analysis"] = CurveAnalysisOutput(
        curve_regime="flat/slightly inverted",
        key_spreads={"3m2y": -59.0, "3m5y": -83.0, "2s5s": -24.0, "2s10s": -32.0},
        zscores={"3m2y": -2.14, "3m5y": -1.82, "2s5s": -0.73, "2s10s": -1.44},
        signals=[
            CurveSignal("3m2y Bull Flattener Reversal", "3m2y", -59.0, -2.14,
                        StrategyDirection.LONG,
                        "3m2y at -59bps is 2.1σ extreme; historically precedes rally in front-end.",
                        0.76),
            CurveSignal("SR3H6 Outright Long", "1y", 0.0, -1.82,
                        StrategyDirection.LONG,
                        "H6 pricing only 1.5 cuts vs macro expectation of 2+.",
                        0.68),
            CurveSignal("2s10s Normalisation", "2s10s", -32.0, -1.44,
                        StrategyDirection.LONG,
                        "2s10s inversion at -32bps unlikely to deepen with easing cycle underway.",
                        0.55),
        ],
        forward_rates={"1y_start 1y_fwd": 4.65, "2y_start 1y_fwd": 4.28},
        raw_analysis="Curve is flat/inverted with statistically extreme short-end inversion.",
    )

    state["risk_report"] = RiskReport(
        net_dv01=4270.0,
        dv01_by_tenor={
            "SR3H5": 820.0, "SR3M5": 460.0, "SR3U5": 712.0,
            "SR3Z5": -960.0, "SR3H6": -605.0, "SR3M6": 3843.0,
        },
        vol_regime="elevated",
        move_index=128.4,
        scenario_pnl={
            "−50bp": 213500, "−25bp": 106750, "−10bp": 42700,
            "Base": 0,
            "+10bp": -42700, "+25bp": -106750, "+50bp": -213500,
        },
        risk_flags=[],
        position_sizing={"bull_flattener": 8_000_000, "SR3H6_long": 5_000_000},
        raw_analysis="Net long DV01 portfolio. Elevated vol warrants half-size positions.",
    )

    state["strategy_output"] = StrategyOutput(
        strategies=[
            TradingStrategy(
                "Bull Flattener H5–Z5",
                "Long SR3H5, short SR3Z5 — express front-end rally vs stable back-end",
                StrategyDirection.LONG,
                ["SR3H5", "SR3Z5"],
                "3m2y at 2.1σ extreme; macro confirms two cuts in 2025. Positioning supports.",
                "Elevated MOVE (128) warrants half-size. Max loss −$106k at +25bp.",
                2500.0, 0.76, True, "3m",
            ),
            TradingStrategy(
                "SR3H6 Outright Long",
                "Long SR3H6 outright — market under-pricing 2025 cuts",
                StrategyDirection.LONG,
                ["SR3H6"],
                "H6 pricing 1.5 cuts; Fed signals 2. 50bp of repricing opportunity.",
                "Single-tenor concentration; limit to $5M notional.",
                1200.0, 0.68, True, "1m",
            ),
            TradingStrategy(
                "FOMC Event Straddle Mar-25",
                "Vol play into March FOMC — elevated uncertainty warrants straddle",
                StrategyDirection.NEUTRAL,
                ["SR3H5"],
                "MOVE at 128; March FOMC has binary outcome risk (cut vs hold).",
                "Theta decay is main risk; size to 2 contracts max.",
                500.0, 0.62, True, "event-driven",
            ),
        ],
        top_strategy=None,
        market_summary=(
            "SOFR curve is flat/inverted with extreme short-end levels. Macro points to "
            "2 cuts in 2025. Best opportunity: bull flattener expressing 3m2y normalisation. "
            "Elevated vol (MOVE 128) warrants smaller position sizes across all strategies."
        ),
        action_required=True,
        generated_at=datetime.now().isoformat(),
    )
    state["strategy_output"].top_strategy = state["strategy_output"].strategies[0]

    state["agent_statuses"] = {
        "macro": AgentStatus.DONE, "market": AgentStatus.DONE,
        "risk":  AgentStatus.DONE, "strategy": AgentStatus.DONE,
    }
    state["messages"] = [
        "[macro] started",
        "[macro] Analysing Fed policy for 2025-01-15",
        "[macro] outlook=bullish, cuts=2.0, confidence=72%",
        "[macro] done",
        "[market] started",
        "[market] Analysing curve structure and spreads",
        "[market] regime=flat/slightly inverted, 3 signals generated",
        "[market] done",
        "[risk] started",
        "[risk] Running DV01, vol, and scenario analysis",
        "[risk] net_dv01=$4,270, vol=elevated, flags=0",
        "[risk] done",
        "[strategy] started",
        "[strategy] Synthesising strategies from all agent outputs",
        "[strategy] 3 strategies generated, top: 'Bull Flattener H5–Z5' (76%)",
        "[strategy] done",
    ]
    return state


# ── Use real result or synthetic preview ──────────────────────────
display_state = st.session_state.result or get_synthetic_state()
is_preview = st.session_state.result is None

if is_preview:
    st.info("💡 Showing **preview data** — enter your Anthropic API key and click Run Analysis for live results.")


# ── Agent status bar ──────────────────────────────────────────────
st.markdown("#### Agent Status")
agent_cols = st.columns(4)
agent_labels = {
    "macro":    ("🧠", "MacroAgent"),
    "market":   ("📐", "MarketStructure"),
    "risk":     ("🛡️",  "RiskAgent"),
    "strategy": ("💡",  "StrategyAgent"),
}
statuses = display_state.get("agent_statuses", {})
for i, (key, (icon, label)) in enumerate(agent_labels.items()):
    status = str(statuses.get(key, "idle"))
    css_class = f"badge-{status.split('.')[-1].lower()}"
    with agent_cols[i]:
        st.markdown(
            f"<div class='metric-card' style='text-align:center'>"
            f"<div style='font-size:22px'>{icon}</div>"
            f"<div class='metric-label' style='margin-top:4px'>{label}</div>"
            f"<span class='agent-badge {css_class}'>{status.split('.')[-1].upper()}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")

# ── Top metrics strip ─────────────────────────────────────────────
macro = display_state.get("macro_context")
risk  = display_state.get("risk_report")
curve = display_state.get("curve_analysis")

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    outlook = macro.rate_outlook.value.upper() if macro else "—"
    colour  = "#4caf7d" if outlook == "BULLISH" else ("#e05c5c" if outlook == "BEARISH" else "#f5a623")
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Rate Outlook</div>"
        f"<div class='metric-value' style='color:{colour}'>{outlook}</div></div>",
        unsafe_allow_html=True,
    )
with m2:
    cuts = f"{macro.expected_easing_bps:.1f}" if macro else "—"
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Cuts Expected 2025</div>"
        f"<div class='metric-value'>{cuts}</div></div>",
        unsafe_allow_html=True,
    )
with m3:
    dv01 = f"${risk.net_dv01:,.0f}" if risk else "—"
    dv01_col = "#e05c5c" if risk and risk.net_dv01 < 0 else "#4caf7d"
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Net DV01 ($/bp)</div>"
        f"<div class='metric-value' style='color:{dv01_col}'>{dv01}</div></div>",
        unsafe_allow_html=True,
    )
with m4:
    vol = risk.vol_regime.upper() if risk else "—"
    move = f"MOVE {risk.move_index:.1f}" if risk else ""
    vol_col = "#e05c5c" if vol in ("ELEVATED", "HIGH") else "#f5a623" if vol == "NORMAL" else "#4caf7d"
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Vol Regime</div>"
        f"<div class='metric-value' style='color:{vol_col}'>{vol}</div>"
        f"<div style='font-size:11px;color:#8b92a5;font-family:monospace'>{move}</div></div>",
        unsafe_allow_html=True,
    )
with m5:
    regime = curve.curve_regime.title() if curve else "—"
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Curve Regime</div>"
        f"<div class='metric-value' style='font-size:16px;padding-top:4px'>{regime}</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("---")

# ── Main content: left + right columns ───────────────────────────
left, right = st.columns([1.6, 1], gap="large")


with left:

    # ── Yield curve chart ─────────────────────────────────────────
    if show_curve:
        st.markdown("#### 📉 SOFR OIS Yield Curve")

        tenors      = [0.08, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
        tenor_labels = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"]

        # Current (flat/slightly inverted)
        current_rates = [5.31, 5.31, 5.18, 4.97, 4.72, 4.61, 4.48]
        # Prior week (steeper)
        prior_rates   = [5.32, 5.33, 5.22, 5.05, 4.82, 4.73, 4.62]

        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=tenor_labels, y=prior_rates,
            mode="lines+markers",
            name="Prior Week",
            line=dict(color="#3d4f7c", width=1.5, dash="dot"),
            marker=dict(size=5),
        ))
        fig_curve.add_trace(go.Scatter(
            x=tenor_labels, y=current_rates,
            mode="lines+markers",
            name="Current",
            line=dict(color="#5b8dd9", width=2.5),
            marker=dict(size=7, color="#5b8dd9"),
            fill="tozeroy",
            fillcolor="rgba(91,141,217,0.07)",
        ))
        fig_curve.update_layout(
            height=240,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b92a5", size=11),
            legend=dict(
                orientation="h", y=1.05, x=1, xanchor="right",
                bgcolor="rgba(0,0,0,0)",
            ),
            yaxis=dict(
                gridcolor="#1f2233", title="Rate (%)",
                range=[4.3, 5.5],
            ),
            xaxis=dict(gridcolor="#1f2233"),
        )
        st.plotly_chart(fig_curve, use_container_width=True)

    # ── Spreads z-score heatmap ───────────────────────────────────
    st.markdown("#### 🌡️ Spread Z-Scores (60-day)")

    if curve and curve.zscores:
        zscores = curve.zscores
    else:
        zscores = {"3m2y": -2.14, "3m5y": -1.82, "2s5s": -0.73, "2s10s": -1.44, "5s10s": 0.31}

    spreads_df = pd.DataFrame([
        {"Spread": k, "Z-Score": v, "Level (bps)": curve.key_spreads.get(k, 0) if curve else 0}
        for k, v in zscores.items()
    ])

    fig_z = go.Figure(go.Bar(
        x=spreads_df["Spread"],
        y=spreads_df["Z-Score"],
        marker_color=[
            "#e05c5c" if z < -1.5 else
            "#f5a623" if z < -0.5 else
            "#4caf7d" if z > 1.5 else
            "#8b92a5"
            for z in spreads_df["Z-Score"]
        ],
        text=[f"{z:+.2f}σ" for z in spreads_df["Z-Score"]],
        textposition="outside",
        textfont=dict(size=11, family="monospace"),
    ))
    fig_z.add_hline(y=1.5,  line_dash="dot", line_color="#4caf7d", opacity=0.5)
    fig_z.add_hline(y=-1.5, line_dash="dot", line_color="#e05c5c", opacity=0.5)
    fig_z.add_hline(y=0,    line_color="#2d3047", line_width=1)
    fig_z.update_layout(
        height=220,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b92a5", size=11),
        yaxis=dict(gridcolor="#1f2233", title="Z-Score"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    st.plotly_chart(fig_z, use_container_width=True)

    # ── DV01 ladder ───────────────────────────────────────────────
    st.markdown("#### 🎯 DV01 Ladder ($/bp)")

    if risk and risk.dv01_by_tenor:
        dv01_data = risk.dv01_by_tenor
    else:
        dv01_data = {
            "SR3H5": 820.0, "SR3M5": 460.0, "SR3U5": 712.0,
            "SR3Z5": -960.0, "SR3H6": -605.0, "SR3M6": 3843.0,
        }

    dv01_df = pd.DataFrame([
        {"Contract": k, "DV01 ($/bp)": v}
        for k, v in dv01_data.items()
    ])
    fig_dv = go.Figure(go.Bar(
        x=dv01_df["Contract"],
        y=dv01_df["DV01 ($/bp)"],
        marker_color=["#4caf7d" if v > 0 else "#e05c5c" for v in dv01_df["DV01 ($/bp)"]],
        text=[f"${v:,.0f}" for v in dv01_df["DV01 ($/bp)"]],
        textposition="outside",
        textfont=dict(size=10, family="monospace"),
    ))
    fig_dv.add_hline(y=0, line_color="#2d3047", line_width=1)
    fig_dv.update_layout(
        height=210,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b92a5", size=11),
        yaxis=dict(gridcolor="#1f2233"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    st.plotly_chart(fig_dv, use_container_width=True)

    # ── Scenario P&L ──────────────────────────────────────────────
    if show_scenarios:
        st.markdown("#### 📊 Scenario P&L")
        scenario_data = risk.scenario_pnl if risk and risk.scenario_pnl else {
            "−50bp": 213500, "−25bp": 106750, "−10bp": 42700,
            "Base": 0,
            "+10bp": -42700, "+25bp": -106750, "+50bp": -213500,
        }
        sc_labels = list(scenario_data.keys())
        sc_values = list(scenario_data.values())

        fig_sc = go.Figure(go.Bar(
            x=sc_labels,
            y=sc_values,
            marker_color=["#4caf7d" if v >= 0 else "#e05c5c" for v in sc_values],
            text=[f"${v:,.0f}" for v in sc_values],
            textposition="outside",
            textfont=dict(size=10, family="monospace"),
        ))
        fig_sc.add_hline(y=0, line_color="#2d3047", line_width=1)
        fig_sc.update_layout(
            height=210,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b92a5", size=11),
            yaxis=dict(gridcolor="#1f2233", title="P&L (USD)"),
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            showlegend=False,
        )
        st.plotly_chart(fig_sc, use_container_width=True)


with right:

    # ── Strategies ────────────────────────────────────────────────
    st.markdown("#### 💡 Generated Strategies")
    strat_out = display_state.get("strategy_output")

    if strat_out and strat_out.strategies:
        for strat in strat_out.strategies:
            dir_class = f"strat-{strat.direction.value}"
            dir_colour = (
                "#4caf7d" if strat.direction.value == "long" else
                "#e05c5c" if strat.direction.value == "short" else
                "#f5a623"
            )
            dir_label = strat.direction.value.upper()
            conf_pct  = int(strat.confidence * 100)
            aligned   = "✅ Macro-aligned" if strat.macro_aligned else "⚠️ Macro diverges"

            st.markdown(
                f"""<div class='strategy-card {dir_class}'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                  <span style='font-weight:600;color:#e8eaf2;font-size:14px'>{strat.name}</span>
                  <span style='background:#12141f;color:{dir_colour};padding:2px 8px;
                        border-radius:4px;font-size:11px;font-family:monospace'>{dir_label}</span>
                </div>
                <div style='font-size:12px;color:#8b92a5;margin:4px 0'>
                  {', '.join(strat.instruments)} · {strat.time_horizon} · {aligned}
                </div>
                <div style='font-size:12px;color:#b0b7c3;margin-top:6px'>{strat.entry_rationale}</div>
                <div style='margin-top:8px'>
                  <div style='display:flex;justify-content:space-between;
                        font-size:11px;color:#8b92a5;margin-bottom:3px'>
                    <span>Confidence</span><span style='font-family:monospace'>{conf_pct}%</span>
                  </div>
                  <div style='background:#12141f;border-radius:3px;height:4px'>
                    <div style='background:{dir_colour};width:{conf_pct}%;
                          height:4px;border-radius:3px'></div>
                  </div>
                </div>
                </div>""",
                unsafe_allow_html=True,
            )

        if strat_out.market_summary:
            st.markdown("**Market Summary**")
            st.markdown(
                f"<div class='rag-card'><p style='color:#b0b7c3;font-size:13px;margin:0'>"
                f"{strat_out.market_summary}</p></div>",
                unsafe_allow_html=True,
            )

    # ── Macro themes ──────────────────────────────────────────────
    st.markdown("#### 🧠 Macro Analysis")
    if macro:
        for theme in macro.key_themes:
            st.markdown(f"• {theme}")

        if macro.next_move_probability:
            prob = macro.next_move_probability
            labels = list(prob.keys())
            values = [v * 100 for v in prob.values()]
            colours = {"cut": "#4caf7d", "hold": "#f5a623", "hike": "#e05c5c"}
            fig_prob = go.Figure(go.Pie(
                labels=[l.upper() for l in labels],
                values=values,
                hole=0.55,
                marker_colors=[colours.get(l, "#8b92a5") for l in labels],
                textfont=dict(size=11),
                showlegend=True,
            ))
            fig_prob.update_layout(
                height=200,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#8b92a5", size=11),
                legend=dict(orientation="h", y=-0.1, bgcolor="rgba(0,0,0,0)"),
                annotations=[dict(
                    text="Next<br>Move",
                    x=0.5, y=0.5,
                    font=dict(size=12, color="#8b92a5"),
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig_prob, use_container_width=True)

    # ── RAG context feed ──────────────────────────────────────────
    if show_rag:
        st.markdown("#### 📄 RAG Context Feed")
        quotes = macro.relevant_quotes if macro else []
        sources = macro.source_docs if macro else []

        for q in quotes[:3]:
            st.markdown(
                f"<div class='rag-card'>"
                f"<div class='rag-source'>Fed Communication</div>"
                f"<span style='color:#b0b7c3'>{q}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        for s in sources[:2]:
            st.markdown(
                f"<div class='rag-card'>"
                f"<div class='rag-source'>Source Document</div>"
                f"<span style='color:#b0b7c3'>{s}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Risk flags ────────────────────────────────────────────────
    if risk and risk.risk_flags:
        st.markdown("#### ⚠️ Risk Flags")
        for flag in risk.risk_flags:
            st.warning(flag)
    elif risk:
        st.markdown("#### ✅ Risk Status")
        st.success("All positions within risk limits.")


# ── Agent log ─────────────────────────────────────────────────────
if show_log:
    st.markdown("---")
    st.markdown("#### 🖥️ Agent Execution Log")
    messages = display_state.get("messages", [])
    log_html = ""
    for msg in messages:
        if "] " in msg:
            agent_part, rest = msg.split("] ", 1)
            agent_name = agent_part.strip("[")
            log_html += f"<div class='log-entry'><span>[{agent_name}]</span> {rest}</div>"
        else:
            log_html += f"<div class='log-entry'>{msg}</div>"

    st.markdown(
        f"<div style='background:#0d0f1a;border:1px solid #1f2233;border-radius:8px;"
        f"padding:14px;max-height:220px;overflow-y:auto'>{log_html}</div>",
        unsafe_allow_html=True,
    )


# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#3d4f5e;font-size:12px'>"
    "SOFR Trading Intelligence Platform · Agentic AI · "
    "Built with LangGraph + Claude + Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
