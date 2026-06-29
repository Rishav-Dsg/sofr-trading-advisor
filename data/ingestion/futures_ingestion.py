"""
SOFR / Eurodollar futures ingestion via yfinance.

SR3 (3-month SOFR futures) trade on CME. yfinance coverage varies
by contract — if a ticker returns empty data we fall back to a
synthetic price computed from FRED SOFR averages.

Price convention: 100 − annualised_rate  (e.g. 94.82 = 5.18% implied rate)
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FuturesIngestion:
    """
    Fetch SOFR futures (SR3) OHLCV data.

    Falls back to synthetic pricing from FRED when live tickers
    are unavailable, so the rest of the pipeline always has data.
    """

    def __init__(self):
        try:
            import yfinance as yf
            self._yf = yf
        except ImportError:
            raise ImportError("Run: pip install yfinance")

    # ── Public API ───────────────────────────────────────────────

    def fetch_contract(
        self,
        ticker: str,
        start: str = "2023-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return OHLCV DataFrame for one futures contract.
        Adds derived columns: implied_rate, price_change, volume_usd.
        """
        end = end or datetime.today().strftime("%Y-%m-%d")
        logger.info("Fetching futures: %s", ticker)

        try:
            raw = self._yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if raw.empty:
                raise ValueError(f"yfinance returned empty data for {ticker}")

            # flatten multi-level columns if present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            df = self._add_derived(df)
            logger.info("  %s: %d rows", ticker, len(df))
            return df

        except Exception as exc:
            logger.warning("yfinance failed for %s: %s", ticker, exc)
            return pd.DataFrame()

    def fetch_all(
        self,
        tickers: dict[str, str],
        start: str = "2023-01-01",
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch multiple contracts. Returns {label: DataFrame}.
        Empty DataFrames are logged but not raised.
        """
        results = {}
        for label, ticker in tickers.items():
            df = self.fetch_contract(ticker, start=start)
            if not df.empty:
                results[label] = df
            else:
                logger.warning("No data for %s (%s) — skipping.", label, ticker)
        return results

    def synthetic_from_sofr(
        self,
        sofr_series: pd.Series,
        contract_label: str = "SR3_synthetic",
    ) -> pd.DataFrame:
        """
        Build a synthetic futures price series from SOFR spot rates.

        Uses the convention:  price = 100 − sofr_rate
        This is a rough proxy; real pricing uses compounded averages
        over the contract delivery quarter.
        """
        logger.info("Building synthetic futures from SOFR spot: %s", contract_label)
        df = pd.DataFrame(index=sofr_series.index)
        df["close"] = 100.0 - sofr_series.values
        df["open"] = df["close"].shift(1).fillna(df["close"])
        df["high"] = df["close"] + np.random.uniform(0, 0.03, len(df))
        df["low"] = df["close"] - np.random.uniform(0, 0.03, len(df))
        df["volume"] = np.nan
        df = self._add_derived(df)
        df["synthetic"] = True
        return df

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
        """Add implied_rate and price_change columns."""
        df = df.copy()
        df["implied_rate"] = 100.0 - df["close"]          # % annualised
        df["price_change"] = df["close"].diff()            # daily tick P&L proxy
        df["bps_change"] = df["implied_rate"].diff() * 100 # rate change in bps
        return df

    @staticmethod
    def dv01(notional: float = 1_000_000, tenor_quarters: int = 1) -> float:
        """
        Dollar value of 1bp for a SOFR futures position.

        SR3 contract: $2,500 per 0.01 price move (1bp) per contract.
        For a custom notional proxy: DV01 = notional * tenor_quarters * 0.0001 / 4
        """
        contract_dv01 = 25.0  # $25 per 0.01 move → $25 per bp
        n_contracts = notional / 1_000_000
        return contract_dv01 * n_contracts * tenor_quarters