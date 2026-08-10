"""
Central configuration. Reads from .env file.
Copy .env.example → .env and fill in your keys.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data" / "storage"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── API Keys ────────────────────────────────────────────────────
FRED_API_KEY: str = os.getenv("FRED_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

# ── LLM Backend ─────────────────────────────────────────────────
# Set LLM_BACKEND=ollama for a local model, or LLM_BACKEND=groq for
# Groq's hosted fast-inference API (no local server needed — good fit
# for cloud deploys like Streamlit Community Cloud).
LLM_BACKEND: str = os.getenv("LLM_BACKEND", "anthropic")  # "anthropic" | "ollama" | "groq"
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5")
OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── FRED Series IDs ─────────────────────────────────────────────
FRED_SERIES = {
    # SOFR
    "sofr":           "SOFR",          # overnight SOFR
    "sofr_30d_avg":   "SOFR30DAYAVG",  # 30-day avg SOFR
    "sofr_90d_avg":   "SOFR90DAYAVG",  # 90-day avg SOFR
    "sofr_180d_avg":  "SOFR180DAYAVG", # 180-day avg SOFR

    # OIS / risk-free curve proxies
    "ois_1m":         "IOER",          # effective lower bound proxy
    "t_1m":           "DGS1MO",        # 1-month Treasury
    "t_3m":           "DGS3MO",        # 3-month Treasury
    "t_6m":           "DGS6MO",        # 6-month Treasury
    "t_1y":           "DGS1",          # 1-year Treasury
    "t_2y":           "DGS2",          # 2-year Treasury
    "t_3y":           "DGS3",          # 3-year Treasury
    "t_5y":           "DGS5",          # 5-year Treasury
    "t_10y":          "DGS10",         # 10-year Treasury

    # Macro
    "fed_funds":      "FEDFUNDS",      # effective fed funds rate
    "cpi_yoy":        "CPIAUCSL",      # CPI all urban
    "core_pce":       "PCEPILFE",      # core PCE (Fed's preferred)
    "unemployment":   "UNRATE",        # unemployment rate
}

# SOFR futures tickers on yfinance (CME SR3 contract proxies)
# SR3 = 3-month SOFR futures; expiry codes: H=Mar, M=Jun, U=Sep, Z=Dec
SOFR_FUTURES_TICKERS = {
    "SR3H5": "SR3H25.CME",
    "SR3M5": "SR3M25.CME",
    "SR3U5": "SR3U25.CME",
    "SR3Z5": "SR3Z25.CME",
    "SR3H6": "SR3H26.CME",
    "SR3M6": "SR3M26.CME",
}

# Fallback: eurodollar-era proxy tickers still available on yfinance
EURODOLLAR_PROXY_TICKERS = {
    "GEH5": "GEH25.CME",
    "GEM5": "GEM25.CME",
    "GEU5": "GEU25.CME",
    "GEZ5": "GEZ25.CME",
}

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
