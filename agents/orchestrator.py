"""
LangGraph Orchestrator — the multi-agent execution graph.

Graph topology:
    START
      │
      ▼
  MacroAgent ──────────────────────────────────┐
      │                                         │
      ▼                                         │ (parallel in future)
  MarketStructureAgent                          │
      │                                         │
      ▼                                         │
  RiskAgent                                     │
      │                                         │
      ▼                                         │
  StrategyAgent ◄──────────────────────────────┘
      │
      ▼
    END

The graph is sequential by default (each agent waits for the prior).
This is correct because:
  - MarketStructureAgent uses MacroAgent's rate outlook to filter signals
  - RiskAgent sizes positions based on the curve signals
  - StrategyAgent needs all three to generate aligned strategies

Each node receives and returns the full PlatformState dict.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from langgraph.graph import StateGraph, END

from .state import PlatformState, AgentStatus
from .macro_agent import MacroAgent
from .market_structure_agent import MarketStructureAgent
from .risk_agent import RiskAgent
from .strategy_agent import StrategyAgent

logger = logging.getLogger(__name__)


class SOFROrchestrator:
    """
    Builds and runs the LangGraph multi-agent pipeline.

    Usage:
        orchestrator = SOFROrchestrator(
            api_key=ANTHROPIC_API_KEY,
            vector_store=store,
            curve=curve,
            curve_analytics=analytics,
            spread_history=spread_df,
            sofr_rate=5.307,
        )
        result = orchestrator.run(query="auto")
        print(result["strategy_output"].market_summary)
    """

    def __init__(
        self,
        api_key: str = "",
        vector_store=None,
        curve=None,
        curve_analytics=None,
        spread_history=None,
        rate_history=None,
        sofr_rate: float = 5.33,
        backend: str = "",
    ):
        import os
        self.api_key = api_key
        self.backend = backend or os.getenv("LLM_BACKEND", "anthropic")
        logger.info("LLM backend: %s", self.backend)

        # Initialise agents — all share the same LLM backend
        self.macro_agent = MacroAgent(
            api_key=api_key,
            vector_store=vector_store,
            sofr_rate=sofr_rate,
            backend=self.backend,
        )
        self.market_agent = MarketStructureAgent(
            api_key=api_key,
            curve=curve,
            curve_analytics=curve_analytics,
            spread_history=spread_history,
            backend=self.backend,
        )
        self.risk_agent = RiskAgent(
            api_key=api_key,
            curve=curve,
            curve_analytics=curve_analytics,
            rate_history=rate_history,
            backend=self.backend,
        )
        self.strategy_agent = StrategyAgent(api_key=api_key, backend=self.backend)

        # Build the graph
        self._graph = self._build_graph()
        logger.info("SOFROrchestrator initialised — 4 agents, sequential graph.")

    # ── Graph construction ───────────────────────────────────────

    def _build_graph(self):
        """
        Build the LangGraph StateGraph.

        Each node is a Python function that takes + returns a dict
        (the PlatformState). LangGraph merges the returned dict back
        into the shared state.
        """
        graph = StateGraph(dict)
        print("Building graph using dict state schema")

        # Register nodes
        graph.add_node("macro_agent",   self._run_macro)
        graph.add_node("market_agent",  self._run_market)
        graph.add_node("risk_agent",    self._run_risk)
        graph.add_node("strategy_agent", self._run_strategy)

        # Sequential edges
        graph.set_entry_point("macro_agent")
        graph.add_edge("macro_agent",   "market_agent")
        graph.add_edge("market_agent",  "risk_agent")
        graph.add_edge("risk_agent",    "strategy_agent")
        graph.add_edge("strategy_agent", END)

        return graph.compile()
    
    def _ensure_state(self, state: dict) -> PlatformState:
        state.setdefault("messages", [])
        state.setdefault("errors", [])

        state.setdefault(
            "agent_statuses",
            {
                "macro": AgentStatus.IDLE,
                "market": AgentStatus.IDLE,
                "risk": AgentStatus.IDLE,
                "strategy": AgentStatus.IDLE,
            },
        )

        return PlatformState(state)

    # ── Node functions (LangGraph requires dict in, dict out) ────

    def _run_macro(self, state):
        ps = self._ensure_state(state)
        return dict(self.macro_agent.run(ps))

    def _run_market(self, state):
        ps = self._ensure_state(state)
        return dict(self.market_agent.run(ps))


    def _run_risk(self, state):
        ps = self._ensure_state(state)
        return dict(self.risk_agent.run(ps))


    def _run_strategy(self, state):
        ps = self._ensure_state(state)
        return dict(self.strategy_agent.run(ps))

    # ── Public API ───────────────────────────────────────────────

    def run(
        self,
        query: str = "auto",
        run_date: Optional[str] = None,
    ) -> PlatformState:
        """
        Execute the full multi-agent pipeline.

        Args:
            query:    natural language query, or "auto" for autonomous analysis
            run_date: override the date (defaults to today)

        Returns the final PlatformState with all agent outputs populated.
        """
        run_date = run_date or datetime.today().strftime("%Y-%m-%d")
        initial_state = PlatformState.initial(run_date=run_date, query=query)

        logger.info("=" * 60)
        logger.info("SOFROrchestrator.run() | date=%s | query=%r", run_date, query)
        logger.info("=" * 60)

        final_state = self._graph.invoke(initial_state)

        print("\n" + "="*80)
        print("DEBUG final_state type:", type(final_state))
        print("DEBUG final_state value:", final_state)
        print("="*80 + "\n")

        result = PlatformState(final_state)

        self._log_summary(result)
        return result

    def run_single_agent(
        self,
        agent_name: str,
        state: Optional[PlatformState] = None,
    ) -> PlatformState:
        """
        Run a single agent in isolation (useful for testing / debugging).

        Args:
            agent_name: "macro" | "market" | "risk" | "strategy"
            state:      optional pre-populated state
        """
        if state is None:
            state = PlatformState.initial(
                run_date=datetime.today().strftime("%Y-%m-%d")
            )

        agents = {
            "macro":    self.macro_agent,
            "market":   self.market_agent,
            "risk":     self.risk_agent,
            "strategy": self.strategy_agent,
        }

        agent = agents.get(agent_name)
        if agent is None:
            raise ValueError(f"Unknown agent: {agent_name!r}. Choose from {list(agents)}")

        return agent.run(state)

    # ── Logging ──────────────────────────────────────────────────

    def _log_summary(self, state: PlatformState) -> None:
        logger.info("─" * 60)
        logger.info("Pipeline complete.")

        statuses = state.get("agent_statuses", {})
        for agent, status in statuses.items():
            icon = "✓" if status == AgentStatus.DONE else ("✗" if status == AgentStatus.ERROR else "?")
            logger.info("  %s %s: %s", icon, agent, status)

        errors = state.get("errors", [])
        if errors:
            logger.warning("Errors: %s", errors)

        strat = state.get("strategy_output")
        if strat and strat.strategies:
            logger.info("Strategies generated: %d", len(strat.strategies))
            for s in strat.strategies:
                logger.info(
                    "  [%.0f%%] %s | %s | %s",
                    s.confidence * 100, s.name, s.direction.value,
                    ", ".join(s.instruments),
                )
        logger.info("─" * 60)


# ── Convenience factory ──────────────────────────────────────────

def build_orchestrator(
    api_key: str = "",
    fred_api_key: str = "",
    use_real_data: bool = False,
    backend: str = "",
) -> SOFROrchestrator:
    """
    Factory function — builds a complete orchestrator with data layer.

    If use_real_data=True and both API keys are set, fetches live FRED
    data and real Fed documents. Otherwise uses synthetic data.

    `backend` selects the LLM: "anthropic" (default), "ollama", or "groq".
    If not passed explicitly, falls back to the LLM_BACKEND env var.
    When using Ollama, `api_key` can be left blank.

    Typical usage in a script:
        from agents.orchestrator import build_orchestrator
        orch = build_orchestrator(api_key=ANTHROPIC_KEY, fred_api_key=FRED_KEY)
        result = orch.run()

        # or, for local Ollama:
        orch = build_orchestrator(backend="ollama", fred_api_key=FRED_KEY)
    """
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    from rag.scrapers import FOMCMinutesScraper, FedSpeechScraper
    from rag.chunker import DocumentChunker
    from rag.vector_store import VectorStore

    # ── Build vector store ──────────────────────────────────────
    store = VectorStore()  # in-memory

    logger.info("Loading Fed documents into vector store …")
    minutes  = FOMCMinutesScraper().fetch(max_docs=6)
    speeches = FedSpeechScraper().fetch(max_docs=8)
    all_docs = minutes + speeches

    chunker = DocumentChunker(chunk_size=200, overlap=40)
    chunks  = chunker.chunk_documents(all_docs)
    n = store.ingest_chunks(chunks)
    logger.info("Ingested %d chunks from %d documents.", n, len(all_docs))

    # ── Build curve ─────────────────────────────────────────────
    curve = None
    analytics = None
    spread_history = None
    rate_history = None
    sofr_rate = 5.307

    if use_real_data and fred_api_key:
        print("=" * 60)
        print("REAL DATA MODE")
        print("use_real_data =", use_real_data)
        print("fred_api_key =", bool(fred_api_key))
        print("=" * 60)
        try:
            from data.ingestion import FREDIngestion
            from data.curve import SOFRCurveBuilder, CurveAnalytics
            from config import FRED_SERIES

            fred = FREDIngestion(api_key=fred_api_key)
            fred_df = fred.fetch_multiple(
                {k: v for k, v in FRED_SERIES.items() if k in [
                    "sofr", "sofr_30d_avg", "sofr_90d_avg", "sofr_180d_avg",
                    "t_3m", "t_1y", "t_2y", "t_5y", "t_10y",
                ]},
                start="2023-01-01",
            )
            print("\nFRED DATA")
            print(fred_df.tail())
            print()
            builder   = SOFRCurveBuilder()
            curve     = builder.build(fred_df)
            print("\nCURVE")
            print(curve.to_dataframe())
            print()
            analytics = CurveAnalytics()
            history   = builder.build_history(fred_df, freq="W")
            spread_history = analytics.historical_spreads(history)
            print("\nSPREAD HISTORY")
            print(spread_history.tail())
            print()
            rate_history = fred_df["sofr"].dropna()
            sofr_rate = float(fred_df["sofr"].dropna().iloc[-1])
            logger.info("Live FRED data loaded. SOFR: %.3f%%", sofr_rate)
        except Exception as exc:
            logger.warning("Could not load live data: %s — using synthetic.", exc)

    return SOFROrchestrator(
        api_key=api_key,
        vector_store=store,
        curve=curve,
        curve_analytics=analytics,
        spread_history=spread_history,
        rate_history=rate_history,
        sofr_rate=sofr_rate,
        backend=backend,
    )