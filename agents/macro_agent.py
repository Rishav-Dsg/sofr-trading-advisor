"""
MacroAgent — Federal Reserve policy analysis via RAG.

Architecture change: retrieval-then-prompt instead of tool calling.

Old flow (unreliable with Qwen):
    LLM decides to call search_fed_docs() → tool result → LLM summarises

New flow (reliable with any local model):
    Python retrieves top-N docs → inject into prompt → LLM summarises
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from .base_agent import BaseAgent
from .state import PlatformState, MacroContext, RateOutlook

from analytics.validators import validate_macro_dict

logger = logging.getLogger(__name__)

_RETRIEVAL_QUERIES = [
    "Federal Reserve interest rate policy outlook 2025 2026",
    "FOMC rate cut hike decision basis points",
    "Fed funds rate inflation labor market",
]

_N_RESULTS_PER_QUERY = 3
_MAX_CHUNK_CHARS     = 400


class MacroAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "macro"

    @property
    def system_prompt(self) -> str:
        return """You are a Federal Reserve policy analyst for a SOFR futures trading desk.

You will be given excerpts from recent FOMC minutes and Fed speeches.

Your job:
1. Determine the rate outlook (bullish = cuts expected, bearish = hikes expected)
2. Estimate expected easing in basis points over the next 12 months
3. Assign probabilities to the next Fed move (cut / hold / hike)
4. Identify 2-3 key policy themes from the documents

Consistency rules:
- expected_easing_bps > 0  =>  rate_outlook must be "bullish"
- expected_easing_bps < 0  =>  rate_outlook must be "bearish"
- expected_easing_bps = 0  =>  rate_outlook should be "neutral"
- If documents are insufficient, use your best estimate and set confidence < 0.5

Return ONLY valid JSON, no explanation, no markdown:
{
  "rate_outlook": "bullish|bearish|neutral|uncertain",
  "expected_easing_bps": 0,
  "next_move_probability": {"cut": 0, "hold": 0, "hike": 0},
  "key_themes": [],
  "relevant_quotes": [],
  "source_docs": [],
  "confidence": 0.0,
  "raw_analysis": ""
}"""

    @property
    def tools(self) -> list:
        return []  # No tool calling — retrieval done in Python

    def __init__(self, api_key: str = "", vector_store=None, sofr_rate: float = None, backend: str = ""):
        super().__init__(api_key=api_key, backend=backend)
        self.vector_store = vector_store
        self.sofr_rate = sofr_rate or 5.33

    def run(self, state: PlatformState) -> PlatformState:
        self.start(state)
        try:
            run_date = state.get("run_date", datetime.today().strftime("%Y-%m-%d"))
            state.log(self.name, f"Analysing Fed policy for {run_date}")

            # Step 1: Retrieve docs (pure Python, no LLM)
            docs = self._retrieve_docs()

            # Step 2: Build prompt with injected context
            prompt = self._build_prompt(run_date, docs)

            # Step 3: Single LLM call
            analysis_text = self.chat(messages=[{"role": "user", "content": prompt}])

            # Step 4: Parse + validate
            parsed = self._parse_json_response(analysis_text)

            if self._is_thin_response(parsed):
                logger.warning("MacroAgent: LLM response too thin — using default macro")
                parsed = self._default_macro()
            else:
                parsed = validate_macro_dict(parsed)

            # Step 5: Auto-correct outlook/easing inconsistency
            parsed = self._fix_outlook_consistency(parsed)

            macro = MacroContext(
                rate_outlook=self._safe_outlook(parsed["rate_outlook"]),
                expected_easing_bps=float(parsed["expected_easing_bps"]),
                next_move_probability=parsed["next_move_probability"],
                key_themes=parsed["key_themes"],
                relevant_quotes=parsed["relevant_quotes"],
                source_docs=parsed["source_docs"],
                confidence=float(parsed["confidence"]),
                raw_analysis=parsed["raw_analysis"],
            )

            state["macro_context"] = macro
            state.log(self.name,
                f"outlook={macro.rate_outlook.value}, "
                f"cuts={macro.expected_easing_bps}, "
                f"confidence={macro.confidence:.0%}")
            self.finish(state)

        except Exception as exc:
            self.error(state, exc)
            state["macro_context"] = MacroContext(
                rate_outlook=RateOutlook.UNCERTAIN,
                expected_easing_bps=50.0,
                raw_analysis=f"Analysis failed: {exc}",
            )
        return state

    def _retrieve_docs(self) -> list[dict]:
        if self.vector_store is None:
            logger.info("MacroAgent: no vector store — LLM will use prior knowledge only")
            return []

        seen: set[str] = set()
        results = []

        try:
            batches = self.vector_store.query_batch(
                _RETRIEVAL_QUERIES, n_results=_N_RESULTS_PER_QUERY
            )
        except Exception as exc:
            logger.warning("MacroAgent batch retrieval failed: %s", exc)
            batches = []

        for hits in batches:
            for hit in hits:
                key = hit.text[:100]
                if key not in seen:
                    seen.add(key)
                    results.append({
                        "text":   hit.text[:_MAX_CHUNK_CHARS],
                        "source": getattr(hit, "source", ""),
                        "date":   getattr(hit, "date", ""),
                        "title":  getattr(hit, "title", ""),
                        "score":  round(getattr(hit, "score", 0.0), 3),
                    })

        results.sort(key=lambda r: r["score"], reverse=True)
        results = results[:8]
        logger.info("MacroAgent: retrieved %d unique chunks", len(results))
        return results

    def _build_prompt(self, run_date: str, docs: list[dict]) -> str:
        header = f"Date: {run_date}\nOvernight SOFR rate: {self.sofr_rate:.3f}%\n\n"

        if docs:
            doc_block = "RETRIEVED FED DOCUMENTS\n" + "=" * 40 + "\n\n"
            for i, doc in enumerate(docs, 1):
                meta = f"[{i}] {doc.get('title', 'Fed Document')} | {doc.get('date', '')} | {doc.get('source', '')}"
                doc_block += f"{meta}\n{doc['text']}\n\n"
        else:
            doc_block = (
                "RETRIEVED FED DOCUMENTS\n" + "=" * 40 + "\n\n"
                "No documents retrieved. Use your knowledge of Fed policy "
                "as of the date above, and set confidence below 0.5.\n\n"
            )

        instruction = "Based on the documents above, produce the JSON macro context. Return ONLY the JSON."
        return header + doc_block + instruction

    def _is_thin_response(self, parsed: dict) -> bool:
        return (
            not parsed
            or (
                not parsed.get("key_themes")
                and not parsed.get("raw_analysis")
                and parsed.get("rate_outlook", "uncertain") in ("uncertain", "")
            )
        )

    def _fix_outlook_consistency(self, parsed: dict) -> dict:
        easing = float(parsed.get("expected_easing_bps", 0.0))
        outlook = parsed.get("rate_outlook", "uncertain")
        if easing > 0 and outlook == "bearish":
            logger.warning("MacroAgent: correcting outlook bearish->bullish (easing=+%.0f)", easing)
            parsed["rate_outlook"] = "bullish"
        elif easing < 0 and outlook == "bullish":
            logger.warning("MacroAgent: correcting outlook bullish->bearish (easing=%.0f)", easing)
            parsed["rate_outlook"] = "bearish"
        return parsed

    def _safe_outlook(self, val: str) -> RateOutlook:
        try:
            return RateOutlook(val.lower())
        except Exception:
            return RateOutlook.UNCERTAIN

    def _default_macro(self) -> dict:
        return {
            "rate_outlook": "bullish",
            "expected_easing_bps": 50.0,
            "next_move_probability": {"cut": 0.55, "hold": 0.43, "hike": 0.02},
            "key_themes": [
                "Fed on gradual easing path",
                "Inflation approaching 2% target",
                "Labor market normalising",
            ],
            "relevant_quotes": ["Fed communications suggest additional easing over the next 12 months"],
            "source_docs": ["default_macro_fallback"],
            "confidence": 0.50,
            "raw_analysis": (
                "No vector store available or LLM response insufficient. "
                "Using default bullish macro view based on recent Fed easing cycle."
            ),
        }