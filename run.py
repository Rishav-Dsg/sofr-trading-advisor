#!/usr/bin/env python3
"""
SOFR Trading Intelligence Platform — Launcher
==============================================
Usage:
    python run.py dashboard     # Streamlit UI  (default)
    python run.py api           # FastAPI backend on :8000
    python run.py pipeline      # Run full pipeline in terminal
    python run.py test          # Run all tests
    python run.py setup         # First-time setup check

LLM backend is controlled by LLM_BACKEND in .env ("anthropic", "ollama", or "groq").
"""
import sys
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def _load_env():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("LLM_BACKEND", "anthropic").lower()


def cmd_dashboard():
    print("🚀 Starting Streamlit dashboard …")
    print("   URL: http://localhost:8501\n")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(ROOT / "dashboard" / "app.py"),
        "--server.headless", "true",
    ])


def cmd_api():
    print("🚀 Starting FastAPI backend …")
    print("   URL: http://localhost:8000")
    print("   Docs: http://localhost:8000/docs\n")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "api.main:app",
        "--reload",
        "--port", "8000",
        "--host", "0.0.0.0",
    ], cwd=ROOT)


def cmd_pipeline():
    """Run the full pipeline in the terminal and print a summary."""
    backend = _load_env()

    if backend == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
    else:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
    fred_key = os.getenv("FRED_API_KEY", "")

    if backend == "anthropic":
        if not api_key or api_key == "your_anthropic_api_key_here":
            print("❌ LLM_BACKEND=anthropic but ANTHROPIC_API_KEY is not set in .env")
            print("   Get a key at https://console.anthropic.com")
            print("   Or switch to a local model: set LLM_BACKEND=ollama in .env")
            sys.exit(1)
    elif backend == "ollama":
        print("ℹ️  Using local Ollama backend — no API key required.")
        print(f"   Model:    {os.getenv('OLLAMA_MODEL', 'qwen2.5')}")
        print(f"   Base URL: {os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}")
        try:
            import requests
            requests.get(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), timeout=2)
        except Exception:
            print("❌ Could not reach Ollama. Is it running?")
            print("   Start it with:  ollama serve")
            print(f"   Then pull a model: ollama pull {os.getenv('OLLAMA_MODEL', 'qwen2.5')}")
            sys.exit(1)
    elif backend == "groq":
        groq_key = os.getenv("GROQ_API_KEY", "")
        if not groq_key or groq_key == "your_groq_api_key_here":
            print("❌ LLM_BACKEND=groq but GROQ_API_KEY is not set in .env")
            print("   Get a free key at https://console.groq.com/keys")
            sys.exit(1)
        print(f"ℹ️  Using Groq backend — model {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
    else:
        print(f"❌ Unknown LLM_BACKEND={backend!r}. Use 'anthropic', 'ollama', or 'groq'.")
        sys.exit(1)

    print("=" * 60)
    print("SOFR Trading Intelligence — Full Pipeline Run")
    print("=" * 60)

    from agents.orchestrator import build_orchestrator

    print(f"\n[1/2] Building orchestrator (backend={backend}) …")
    orch = build_orchestrator(
        api_key=api_key,
        fred_api_key=fred_key,
        use_real_data=True,
        backend=backend,
    )

    print("[2/2] Running 4-agent pipeline …\n")
    result = orch.run(query="auto")

    # ── Print summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    mc = result.get("macro_context")
    if mc:
        print(f"\n🧠 MACRO CONTEXT")
        print(f"   Outlook:  {mc.rate_outlook.value.upper()}")
        print(f"   Expected easing: {mc.expected_easing_bps:.0f} bp")
        print(f"   Confidence: {mc.confidence:.0%}")
        if mc.key_themes:
            print(f"   Themes:")
            for t in mc.key_themes[:3]:
                print(f"     • {t}")

    ca = result.get("curve_analysis")
    if ca:
        print(f"\n📐 CURVE ANALYSIS")
        print(f"   Regime: {ca.curve_regime}")
        if ca.zscores:
            print(f"   Z-scores: " + ", ".join(
                f"{k}={v:+.2f}σ" for k, v in ca.zscores.items()
            ))
        if ca.signals:
            print(f"   Signals ({len(ca.signals)}):")
            for s in ca.signals:
                print(f"     [{s.confidence:.0%}] {s.name} — {s.direction.value}")

    rr = result.get("risk_report")
    if rr:
        print(f"\n🛡️  RISK REPORT")
        print(f"   Net DV01:   ${rr.net_dv01:,.0f}/bp")
        print(f"   Vol regime: {rr.vol_regime} (MOVE {rr.move_index})")
        if rr.risk_flags:
            for f in rr.risk_flags:
                print(f"   ⚠️  {f}")
        else:
            print(f"   ✅ All positions within risk limits")
        if rr.scenario_pnl:
            print(f"   Scenario P&L:")
            for sc, pnl in rr.scenario_pnl.items():
                bar = "▲" if pnl > 0 else "▼"
                print(f"     {sc:>8}: {bar} ${abs(pnl):,.0f}")

    so = result.get("strategy_output")
    if so:
        print(f"\n💡 STRATEGIES ({len(so.strategies)})")
        print(f"   {so.market_summary}")
        print()
        for s in so.strategies:
            print(f"   [{s.confidence:.0%}] {s.name}")
            print(f"          Direction:   {s.direction.value.upper()}")
            print(f"          Instruments: {', '.join(s.instruments)}")
            print(f"          Horizon:     {s.time_horizon}")
            print(f"          DV01 target: ${s.dv01_target:,.0f}/bp")
            print(f"          Rationale:   {s.entry_rationale[:120]}")
            print()

    errors = result.get("errors", [])
    if errors:
        print("⚠️  Errors encountered during run:")
        for e in errors:
            print(f"   - {e}")

    print("=" * 60)
    print("Run complete. Launch the dashboard for the full visual experience:")
    print("   python run.py dashboard")
    print("=" * 60)


def cmd_test():
    print("🧪 Running test suite …\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=ROOT,
    )
    sys.exit(result.returncode)


def cmd_setup():
    """Check environment and guide first-time setup."""
    backend = _load_env()

    print("=" * 60)
    print("SOFR Platform — Setup Check")
    print("=" * 60)

    checks = []

    env_path = ROOT / ".env"
    if env_path.exists():
        checks.append(("✅", ".env file found"))
    else:
        checks.append(("❌", ".env file missing — copy .env.example → .env"))

    checks.append(("ℹ️ ", f"LLM_BACKEND = {backend}"))

    if backend == "anthropic":
        ak = os.getenv("ANTHROPIC_API_KEY", "")
        if ak and ak != "your_anthropic_api_key_here":
            checks.append(("✅", f"ANTHROPIC_API_KEY set ({ak[:8]}…)"))
        else:
            checks.append(("❌", "ANTHROPIC_API_KEY not set — required for agents"))
    elif backend == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5")
        try:
            import requests
            requests.get(base_url, timeout=2)
            checks.append(("✅", f"Ollama reachable at {base_url}"))
        except Exception:
            checks.append(("❌", f"Ollama not reachable at {base_url} — run `ollama serve`"))
        checks.append(("ℹ️ ", f"OLLAMA_MODEL = {model} — make sure you've run `ollama pull {model}`"))
    elif backend == "groq":
        gk = os.getenv("GROQ_API_KEY", "")
        if gk and gk != "your_groq_api_key_here":
            checks.append(("✅", f"GROQ_API_KEY set ({gk[:8]}…)"))
        else:
            checks.append(("❌", "GROQ_API_KEY not set — get one at https://console.groq.com/keys"))
        checks.append(("ℹ️ ", f"GROQ_MODEL = {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}"))

    fk = os.getenv("FRED_API_KEY", "")
    if fk and fk != "your_fred_api_key_here":
        checks.append(("✅", f"FRED_API_KEY set ({fk[:8]}…) — live data enabled"))
    else:
        checks.append(("⚠️ ", "FRED_API_KEY not set — will use synthetic data"))

    packages = [
        ("langgraph",            "langgraph"),
        ("sentence_transformers","sentence-transformers"),
        ("streamlit",            "streamlit"),
        ("fastapi",              "fastapi"),
        ("fredapi",              "fredapi"),
        ("sklearn",              "scikit-learn"),
        ("plotly",               "plotly"),
        ("scipy",                "scipy"),
    ]
    if backend == "anthropic":
        packages.append(("anthropic", "anthropic"))
    elif backend == "groq":
        packages.append(("groq", "groq"))
    else:
        packages.append(("langchain_ollama", "langchain-ollama"))

    for mod, pkg in packages:
        try:
            __import__(mod)
            checks.append(("✅", f"{pkg} installed"))
        except ImportError:
            checks.append(("❌", f"{pkg} missing — pip install {pkg}"))

    print()
    for icon, msg in checks:
        print(f"  {icon}  {msg}")

    errors = [m for i, m in checks if i == "❌"]

    print()
    if not errors:
        print("🎉 Setup looks good! Run the dashboard with:")
        print("      python run.py dashboard")
    else:
        print(f"⚠️  {len(errors)} issue(s) to fix before running agents.")
    print()


COMMANDS = {
    "dashboard": cmd_dashboard,
    "api":       cmd_api,
    "pipeline":  cmd_pipeline,
    "test":      cmd_test,
    "setup":     cmd_setup,
}

if __name__ == "__main__":
    cmd_name = sys.argv[1] if len(sys.argv) > 1 else "dashboard"
    fn = COMMANDS.get(cmd_name)
    if fn is None:
        print(f"Unknown command: {cmd_name!r}")
        print(f"Available: {', '.join(COMMANDS)}")
        sys.exit(1)
    fn()
