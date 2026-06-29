"""
FRED data ingestion.

Fetches SOFR rates, Treasury yields, and macro series from the
St. Louis Fed FRED API. Falls back to cached CSV if API key is
not set or the network is unavailable.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FREDIngestion:
    """
    Wrapper around fredapi with local CSV caching.

    Usage:
        fred = FREDIngestion(api_key="your_key")
        sofr = fred.fetch("SOFR", start="2022-01-01")
    """

    CACHE_TTL_HOURS = 4  # refresh cache after 4 hours

    def __init__(self, api_key: str = "", cache_dir: Path = Path("data/storage/fred")):
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

        if api_key:
            try:
                from fredapi import Fred
                self._client = Fred(api_key=api_key)
                logger.info("FRED client initialised with API key.")
            except ImportError:
                logger.warning("fredapi not installed. Run: pip install fredapi")
        else:
            logger.warning(
                "No FRED_API_KEY set. Will use cached data only. "
                "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
            )

    # ── Public API ───────────────────────────────────────────────

    def fetch(
        self,
        series_id: str,
        start: str = "2020-01-01",
        end: Optional[str] = None,
        force_refresh: bool = False,
    ) -> pd.Series:
        """
        Return a pandas Series for *series_id* from FRED.

        Checks the local cache first; hits the API only when the
        cache is stale or force_refresh=True.
        """
        end = end or datetime.today().strftime("%Y-%m-%d")
        cache_path = self.cache_dir / f"{series_id}.csv"

        if not force_refresh and self._cache_valid(cache_path):
            logger.debug("Cache hit: %s", series_id)
            return self._load_cache(cache_path, start, end)

        if self._client is None:
            if cache_path.exists():
                logger.warning("No API key — serving stale cache for %s", series_id)
                return self._load_cache(cache_path, start, end)
            raise RuntimeError(
                f"No FRED API key and no cached data for {series_id}. "
                "Set FRED_API_KEY in your .env file."
            )

        logger.info("Fetching %s from FRED …", series_id)
        try:
            series = self._client.get_series(series_id, observation_start=start)
            series.name = series_id
            self._save_cache(series, cache_path)
            return series.loc[start:end]
        except Exception as exc:
            print("=" * 60)
            print("FRED ERROR")
            print(exc)
            print("=" * 60)
            logger.error("FRED fetch failed for %s: %s", series_id, exc)
            if cache_path.exists():
                logger.warning("Falling back to cache for %s", series_id)
                return self._load_cache(cache_path, start, end)
            raise

    def fetch_multiple(
        self,
        series_map: dict[str, str],
        start: str = "2020-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch several series at once and return a DataFrame.

        Args:
            series_map: {column_name: fred_series_id}
                e.g. {"sofr": "SOFR", "t_2y": "DGS2"}
        """
        frames: dict[str, pd.Series] = {}
        for col, sid in series_map.items():
            try:
                frames[col] = self.fetch(sid, start=start, end=end)
                time.sleep(0.1)  # be polite to FRED
            except Exception as exc:
                logger.error("Skipping %s (%s): %s", col, sid, exc)

        if not frames:
            raise RuntimeError("No series could be fetched from FRED.")

        df = pd.DataFrame(frames)
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        return df

    # ── Cache helpers ────────────────────────────────────────────

    def _cache_valid(self, path: Path) -> bool:
        if not path.exists():
            return False
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        return age < timedelta(hours=self.CACHE_TTL_HOURS)

    def _save_cache(self, series: pd.Series, path: Path) -> None:
        series.to_csv(path, header=True)
        logger.debug("Cached %s → %s", series.name, path)

    def _load_cache(self, path: Path, start: str, end: str) -> pd.Series:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        series = df.iloc[:, 0]
        series.index = pd.to_datetime(series.index)
        return series.loc[start:end]