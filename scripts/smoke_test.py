#!/usr/bin/env python3
"""
Smoke Test — Verify all dependencies and API connections work.
Phase 1, Step 1.6: All connections must be verified with real responses.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))


def test_imports():
    """Test all critical imports work"""
    print("=" * 70)
    print("1. TESTING IMPORTS")
    print("=" * 70)

    failures = []

    modules = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("yfinance", "yfinance"),
        ("fredapi", "fredapi"),
        ("py_vollib", "py_vollib"),
        ("py_lets_be_rational", "py_lets_be_rational"),
        ("statsmodels", "statsmodels"),
        ("requests", "requests"),
        ("httpx", "httpx"),
        ("matplotlib", "matplotlib"),
        ("plotly", "plotly"),
        ("dotenv", "dotenv"),
    ]

    for display_name, module_name in modules:
        try:
            __import__(module_name)
            print(f"  OK  {display_name}")
        except ImportError as e:
            print(f"  FAIL  {display_name}: {e}")
            failures.append(display_name)

    # Test ace_core import
    try:
        from ace_core.core.regime_detector import UniversalRegimeDetector, RegimeState
        from ace_core.core.adaptive_memory import StrategyMemory
        from ace_core.core.universal_ensemble import UniversalEnsembleForecaster
        from ace_core.metrics import calculate_metrics
        print(f"  OK  ace_core (regime_detector, adaptive_memory, ensemble, metrics)")
    except ImportError as e:
        print(f"  FAIL  ace_core: {e}")
        failures.append("ace_core")

    if failures:
        print(f"\n  FAILED imports: {failures}")
    else:
        print(f"\n  All imports passed.")

    return len(failures) == 0


def test_ace_core_functional():
    """Test ace_core components work with real data"""
    print("\n" + "=" * 70)
    print("2. TESTING ACE_CORE FUNCTIONAL")
    print("=" * 70)

    import numpy as np
    from ace_core.core.regime_detector import UniversalRegimeDetector
    from ace_core.core.adaptive_memory import StrategyMemory
    from ace_core.metrics import calculate_metrics

    # Test regime detector with synthetic data
    np.random.seed(42)
    stable_data = np.cumsum(np.random.normal(0, 1, 100)) + 100

    detector = UniversalRegimeDetector(window_size=30, historical_window=90)
    state = detector.detect_regime(stable_data)

    print(f"  Regime detector: type={state.regime_type}, rho={state.current_rho:.3f}, confidence={state.confidence:.2f}")
    assert state.regime_type in ['stable', 'volatile', 'transitioning', 'unknown'], f"Invalid regime: {state.regime_type}"
    print(f"  OK  Regime detector functional")

    # Test strategy memory
    memory = StrategyMemory()
    memory.record_success(codons=['naive_persistence', 'seasonal_avg'], performance_score=0.92, threshold=0.85)
    memory.record_success(codons=['naive_persistence'], performance_score=0.70, threshold=0.85)

    value = memory.get_codon_value('naive_persistence')
    conf = memory.get_codon_confidence('naive_persistence')
    print(f"  Strategy memory: naive_persistence value={value:.2f}, confidence={conf:.2f}")
    assert 0 <= value <= 1, f"Invalid value: {value}"
    print(f"  OK  Strategy memory functional")

    # Test metrics
    predictions = np.array([100, 105, 103])
    actuals = np.array([101, 104, 102])
    metrics = calculate_metrics(predictions, actuals)
    print(f"  Metrics: MAE={metrics['mae']:.2f}, MAPE={metrics['mape']:.2f}%")
    assert metrics['mae'] > 0, "MAE should be positive"
    print(f"  OK  Metrics functional")

    return True


def test_yfinance():
    """Test yfinance with real market data"""
    print("\n" + "=" * 70)
    print("3. TESTING YFINANCE (real market data)")
    print("=" * 70)

    import yfinance as yf

    ticker = yf.Ticker("LOW")

    # Get recent price history
    hist = ticker.history(period="5d")
    if hist.empty:
        print(f"  FAIL  No price data returned for LOW")
        return False

    latest = hist.iloc[-1]
    print(f"  LOW latest close: ${latest['Close']:.2f}")
    print(f"  LOW latest volume: {latest['Volume']:,.0f}")
    print(f"  Date range: {hist.index[0].strftime('%Y-%m-%d')} to {hist.index[-1].strftime('%Y-%m-%d')}")

    # Test options chain
    try:
        expirations = ticker.options
        if expirations:
            print(f"  Options expirations available: {len(expirations)} (first: {expirations[0]}, last: {expirations[-1]})")

            # Get the nearest expiration chain
            chain = ticker.option_chain(expirations[0])
            n_calls = len(chain.calls)
            n_puts = len(chain.puts)
            print(f"  Nearest expiry chain: {n_calls} calls, {n_puts} puts")

            if n_calls > 0:
                atm_call = chain.calls.iloc[len(chain.calls) // 2]
                print(f"  Sample call: strike=${atm_call['strike']:.2f}, bid=${atm_call['bid']:.2f}, ask=${atm_call['ask']:.2f}, IV={atm_call['impliedVolatility']:.4f}")

            print(f"  OK  yfinance options chain working")
        else:
            print(f"  WARN  No options expirations returned (may be non-trading hours)")
    except Exception as e:
        print(f"  WARN  Options chain test: {e}")

    print(f"  OK  yfinance price data working")
    return True


def test_fred():
    """Test FRED API with real macro data"""
    print("\n" + "=" * 70)
    print("4. TESTING FRED API (macro data)")
    print("=" * 70)

    fred_key = os.getenv('FRED_API_KEY', '')
    if not fred_key:
        print(f"  SKIP  FRED_API_KEY not set in .env")
        print(f"  ACTION: Get free key at https://fred.stlouisfed.org/docs/api/api_key.html")
        return None  # Skip, not fail

    from fredapi import Fred
    fred = Fred(api_key=fred_key)

    try:
        # Test fetching 10-year Treasury yield
        dgs10 = fred.get_series('DGS10', observation_start='2024-01-01')
        latest = dgs10.dropna().iloc[-1]
        print(f"  10-Year Treasury Yield: {latest:.2f}%")
        print(f"  Data points: {len(dgs10)}")

        # Test VIX
        vix = fred.get_series('VIXCLS', observation_start='2024-01-01')
        latest_vix = vix.dropna().iloc[-1]
        print(f"  VIX: {latest_vix:.2f}")

        print(f"  OK  FRED API working")
        return True
    except Exception as e:
        print(f"  FAIL  FRED API: {e}")
        return False


def test_openrouter():
    """Test OpenRouter API connection"""
    print("\n" + "=" * 70)
    print("5. TESTING OPENROUTER (AI factor graph generation)")
    print("=" * 70)

    api_key = os.getenv('OPENROUTER_API_KEY', '')
    if not api_key:
        print(f"  SKIP  OPENROUTER_API_KEY not set in .env")
        return None

    import requests

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/gpt-4.1-nano",
                "messages": [
                    {"role": "user", "content": "Reply with exactly: SMOKE_TEST_OK"}
                ],
                "max_tokens": 20,
                "temperature": 0,
            },
            timeout=30,
        )

        if response.status_code == 200:
            data = response.json()
            reply = data['choices'][0]['message']['content'].strip()
            print(f"  OpenRouter response: {reply}")
            print(f"  Model: {data.get('model', 'unknown')}")
            print(f"  OK  OpenRouter API working")
            return True
        else:
            print(f"  FAIL  OpenRouter status {response.status_code}: {response.text[:200]}")
            return False
    except Exception as e:
        print(f"  FAIL  OpenRouter: {e}")
        return False


def test_tradier():
    """Test Tradier API connection"""
    print("\n" + "=" * 70)
    print("6. TESTING TRADIER (options chain data)")
    print("=" * 70)

    token = os.getenv('TRADIER_API_TOKEN', '')
    base_url = os.getenv('TRADIER_BASE_URL', 'https://sandbox.tradier.com')

    if not token:
        print(f"  SKIP  TRADIER_API_TOKEN not set in .env")
        print(f"  ACTION: Sign up at https://developer.tradier.com for free sandbox access")
        return None

    import requests

    try:
        response = requests.get(
            f"{base_url}/v1/markets/options/chains",
            params={"symbol": "LOW", "expiration": "2026-05-16"},
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            },
            timeout=15,
        )

        if response.status_code == 200:
            data = response.json()
            options = data.get('options', {}).get('option', [])
            print(f"  Tradier returned {len(options)} option contracts for LOW")
            if options:
                sample = options[0]
                print(f"  Sample: {sample.get('description', 'N/A')}")
            print(f"  OK  Tradier API working")
            return True
        else:
            print(f"  FAIL  Tradier status {response.status_code}: {response.text[:200]}")
            return False
    except Exception as e:
        print(f"  FAIL  Tradier: {e}")
        return False


def test_options_math():
    """Test options pricing math libraries"""
    print("\n" + "=" * 70)
    print("7. TESTING OPTIONS MATH")
    print("=" * 70)

    from py_vollib.black_scholes import black_scholes as bs
    from py_vollib.black_scholes.implied_volatility import implied_volatility as iv
    from py_vollib.black_scholes.greeks.analytical import delta, gamma, theta, vega

    # Price a sample call option
    # S=250, K=250, t=37/365, r=0.04, sigma=0.25
    S = 250.0   # underlying
    K = 250.0   # strike (ATM)
    t = 37/365  # time to expiry in years
    r = 0.04    # risk-free rate
    sigma = 0.25  # implied volatility
    flag = 'c'  # call

    price = bs(flag, S, K, t, r, sigma)
    d = delta(flag, S, K, t, r, sigma)
    g = gamma(flag, S, K, t, r, sigma)
    th = theta(flag, S, K, t, r, sigma)
    v = vega(flag, S, K, t, r, sigma)

    print(f"  ATM Call (S={S}, K={K}, T={t*365:.0f}d, IV={sigma*100:.0f}%)")
    print(f"  Price:  ${price:.2f}")
    print(f"  Delta:  {d:.4f}")
    print(f"  Gamma:  {g:.4f}")
    print(f"  Theta:  ${th:.4f}/day")
    print(f"  Vega:   ${v:.4f}")

    # Test implied vol recovery
    recovered_iv = iv(price, S, K, t, r, flag)
    print(f"  IV recovery: input={sigma:.4f}, recovered={recovered_iv:.4f}, diff={abs(sigma-recovered_iv):.8f}")
    assert abs(sigma - recovered_iv) < 0.001, f"IV recovery failed: {sigma} vs {recovered_iv}"

    print(f"  OK  Options math working")
    return True


def main():
    print("=" * 70)
    print("NAKEDSTRADDLE SMOKE TEST")
    print("=" * 70)
    print()

    results = {}

    results['imports'] = test_imports()
    results['ace_core'] = test_ace_core_functional()
    results['yfinance'] = test_yfinance()
    results['fred'] = test_fred()
    results['openrouter'] = test_openrouter()
    results['tradier'] = test_tradier()
    results['options_math'] = test_options_math()

    print("\n" + "=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)

    passed = 0
    failed = 0
    skipped = 0

    for name, result in results.items():
        if result is True:
            status = "PASS"
            passed += 1
        elif result is False:
            status = "FAIL"
            failed += 1
        else:
            status = "SKIP"
            skipped += 1
        print(f"  {status:4s}  {name}")

    print(f"\n  Total: {passed} passed, {failed} failed, {skipped} skipped")

    if failed > 0:
        print(f"\n  ACTION REQUIRED: Fix {failed} failing tests before proceeding")
        return 1

    if skipped > 0:
        print(f"\n  NOTE: {skipped} tests skipped due to missing API keys")
        print(f"  Missing keys are not blocking for Phase 1 development")

    print(f"\n  Environment is ready for Phase 1 development.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
