"""
Beginner-Friendly Paper Trading Bot (Simulation Only - No Real Money)
====================================================================
Fetches NSE stock prices via Yahoo Finance (`yfinance`, using `.NS` tickers)
and simulates BUY / SELL decisions using a Simple Moving Average (SMA)
crossover strategy with basic position sizing and stop-loss rules.

Setup on your computer:
    pip install yfinance pandas

Usage:
    python paper_trader.py                  # Run live simulation on NSE stocks
    python paper_trader.py --demo           # Run offline with sample price data
    python paper_trader.py --reset          # Reset virtual portfolio to ₹1,00,000

Disclaimer:
    This script is strictly for education and paper trading (virtual money).
    SMA crossover is a simple example strategy and is NOT financial advice.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration (adjust these to experiment)
# ---------------------------------------------------------------------------
WATCHLIST = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
STARTING_CASH_INR = 100_000.0
SHORT_WINDOW = 5          # Fast moving average (trading days)
LONG_WINDOW = 20          # Slow moving average (trading days)
MAX_ALLOCATION_PCT = 0.25 # Invest at most 25% of total portfolio per stock
STOP_LOSS_PCT = 0.05      # Sell automatically if price drops 5% below buy price
TAKE_PROFIT_PCT = 0.10    # Sell automatically if price rises 10% above buy price

PORTFOLIO_FILE = Path("paper_portfolio.json")
TRADES_CSV_FILE = Path("paper_trades.csv")


def load_portfolio() -> dict:
    """Load saved virtual portfolio or initialize a fresh one."""
    if PORTFOLIO_FILE.exists():
        with PORTFOLIO_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "cash": STARTING_CASH_INR,
        "holdings": {},  # symbol -> {"shares": int, "avg_price": float}
        "realized_pnl": 0.0,
    }


def save_portfolio(portfolio: dict) -> None:
    """Persist virtual portfolio to disk."""
    with PORTFOLIO_FILE.open("w", encoding="utf-8") as f:
        json.dump(portfolio, f, indent=2)


def log_trade(
    symbol: str,
    action: str,
    shares: int,
    price: float,
    reason: str,
    pnl: float = 0.0,
) -> None:
    """Append a simulated trade record to paper_trades.csv."""
    file_exists = TRADES_CSV_FILE.exists()
    with TRADES_CSV_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["timestamp", "symbol", "action", "shares", "price_inr", "total_inr", "realized_pnl_inr", "reason"]
            )
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                symbol,
                action,
                shares,
                round(price, 2),
                round(shares * price, 2),
                round(pnl, 2),
                reason,
            ]
        )


def fetch_price_history(symbol: str, demo: bool = False) -> Optional[pd.DataFrame]:
    """Fetch recent daily closing prices from Yahoo Finance or generate demo data."""
    if demo:
        # Synthetic sample prices for offline testing
        base_prices = {
            "RELIANCE.NS": [1260, 1265, 1272, 1268, 1275, 1280, 1285, 1290, 1288, 1295,
                            1302, 1308, 1312, 1318, 1325, 1330, 1338, 1342, 1348, 1355,
                            1360, 1368, 1375, 1380, 1388],
            "TCS.NS":      [4120, 4110, 4095, 4080, 4075, 4060, 4055, 4040, 4035, 4020,
                            4010, 4005, 3995, 3990, 3985, 3975, 3970, 3960, 3955, 3950,
                            3945, 3940, 3930, 3925, 3920],
            "INFY.NS":     [1810, 1815, 1812, 1820, 1825, 1822, 1830, 1835, 1840, 1838,
                            1845, 1850, 1855, 1860, 1858, 1865, 1872, 1878, 1885, 1890,
                            1896, 1902, 1908, 1915, 1922],
            "HDFCBANK.NS": [1720, 1722, 1718, 1725, 1721, 1719, 1724, 1726, 1723, 1720,
                            1725, 1728, 1724, 1722, 1726, 1729, 1727, 1725, 1728, 1730,
                            1729, 1731, 1730, 1732, 1733],
        }
        closes = base_prices.get(symbol, [1000 + i * 2 for i in range(25)])
        return pd.DataFrame({"Close": closes})

    try:
        import yfinance as yf
    except ImportError:
        print("Error: 'yfinance' is not installed. Run: pip install yfinance pandas")
        return None

    df = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=True)
    if df is None or df.empty:
        print(f"Warning: No data returned for {symbol}")
        return None

    # Handle MultiIndex columns if returned by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(symbol, axis=1, level=1) if symbol in df.columns.get_level_values(1) else df.droplevel(1, axis=1)

    return df[["Close"]].dropna()


def evaluate_signal(df: pd.DataFrame) -> tuple[str, float, float, float]:
    """
    Calculate short & long SMAs and return (signal, latest_price, short_sma, long_sma).
    Signal is 'BUY', 'SELL', or 'HOLD'.
    """
    closes = df["Close"].astype(float)
    short_sma = closes.rolling(window=SHORT_WINDOW).mean()
    long_sma = closes.rolling(window=LONG_WINDOW).mean()

    latest_price = float(closes.iloc[-1])
    curr_short = float(short_sma.iloc[-1])
    curr_long = float(long_sma.iloc[-1])
    prev_short = float(short_sma.iloc[-2])
    prev_long = float(long_sma.iloc[-2])

    # Crossover detection
    if prev_short <= prev_long and curr_short > curr_long:
        signal = "BUY"
    elif prev_short >= prev_long and curr_short < curr_long:
        signal = "SELL"
    elif curr_short > curr_long:
        signal = "HOLD (Bullish)"
    else:
        signal = "HOLD (Bearish)"

    return signal, latest_price, curr_short, curr_long


def run_paper_trader(demo: bool = False) -> None:
    """Run one cycle of market check and simulated order execution."""
    portfolio = load_portfolio()
    latest_prices: dict[str, float] = {}

    print(f"\n{'=' * 72}")
    print(f"PAPER TRADING BOT {'[DEMO MODE]' if demo else '[LIVE NSE DATA]'}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 72}")
    print(f"{'Symbol':<14} {'Price (₹)':>10} {'SMA-5':>10} {'SMA-20':>10}  {'Signal'}")
    print(f"{'-' * 72}")

    # First pass: fetch prices and signals
    signals: dict[str, tuple[str, float]] = {}
    for symbol in WATCHLIST:
        df = fetch_price_history(symbol, demo=demo)
        if df is None or len(df) < LONG_WINDOW + 2:
            print(f"{symbol:<14} {'N/A':>10} {'N/A':>10} {'N/A':>10}  Insufficient data")
            continue

        signal, price, s_sma, l_sma = evaluate_signal(df)
        latest_prices[symbol] = price
        signals[symbol] = (signal, price)
        print(f"{symbol:<14} {price:>10.2f} {s_sma:>10.2f} {l_sma:>10.2f}  {signal}")

    # Estimate total equity for position sizing
    holdings_value = sum(
        info["shares"] * latest_prices.get(sym, info["avg_price"])
        for sym, info in portfolio["holdings"].items()
    )
    total_equity = portfolio["cash"] + holdings_value

    # Second pass: simulate risk checks & trades
    print(f"\n{'-' * 72}")
    print("SIMULATED ACTIONS:")
    actions_taken = 0

    for symbol, (signal, price) in signals.items():
        holding = portfolio["holdings"].get(symbol)

        # 1. Check stop-loss / take-profit / SELL signal if we own shares
        if holding and holding["shares"] > 0:
            buy_price = holding["avg_price"]
            change_pct = (price - buy_price) / buy_price

            sell_reason = None
            if change_pct <= -STOP_LOSS_PCT:
                sell_reason = f"Stop-loss triggered ({change_pct * 100:.1f}%)"
            elif change_pct >= TAKE_PROFIT_PCT:
                sell_reason = f"Take-profit triggered (+{change_pct * 100:.1f}%)"
            elif signal == "SELL":
                sell_reason = "Bearish SMA crossover"

            if sell_reason:
                shares = holding["shares"]
                proceeds = shares * price
                pnl = (price - buy_price) * shares
                portfolio["cash"] += proceeds
                portfolio["realized_pnl"] += pnl
                del portfolio["holdings"][symbol]
                log_trade(symbol, "SELL", shares, price, sell_reason, pnl)
                print(f"  [SELL] {shares} x {symbol} @ ₹{price:.2f} | P&L: ₹{pnl:+.2f} | {sell_reason}")
                actions_taken += 1
                continue

        # 2. Check BUY signal if we don't already hold this stock
        if signal == "BUY" and symbol not in portfolio["holdings"]:
            max_budget = min(portfolio["cash"], total_equity * MAX_ALLOCATION_PCT)
            shares_to_buy = int(max_budget // price)
            if shares_to_buy > 0:
                cost = shares_to_buy * price
                portfolio["cash"] -= cost
                portfolio["holdings"][symbol] = {"shares": shares_to_buy, "avg_price": price}
                log_trade(symbol, "BUY", shares_to_buy, price, "Bullish SMA crossover")
                print(f"  [BUY]  {shares_to_buy} x {symbol} @ ₹{price:.2f} | Cost: ₹{cost:.2f}")
                actions_taken += 1

    if actions_taken == 0:
        print("  No simulated trades triggered this run.")

    save_portfolio(portfolio)

    # Summary
    updated_holdings_value = sum(
        info["shares"] * latest_prices.get(sym, info["avg_price"])
        for sym, info in portfolio["holdings"].items()
    )
    updated_total = portfolio["cash"] + updated_holdings_value
    net_return_pct = ((updated_total - STARTING_CASH_INR) / STARTING_CASH_INR) * 100

    print(f"\n{'-' * 72}")
    print("VIRTUAL PORTFOLIO SUMMARY:")
    print(f"  Available Cash : ₹{portfolio['cash']:,.2f}")
    print(f"  Holdings Value : ₹{updated_holdings_value:,.2f}")
    print(f"  Total Value    : ₹{updated_total:,.2f} ({net_return_pct:+.2f}%)")
    print(f"  Realized P&L   : ₹{portfolio['realized_pnl']:+,.2f}")
    if portfolio["holdings"]:
        print("  Open Positions :")
        for sym, info in portfolio["holdings"].items():
            curr = latest_prices.get(sym, info["avg_price"])
            unrealized = (curr - info["avg_price"]) * info["shares"]
            print(f"    - {sym}: {info['shares']} shares @ avg ₹{info['avg_price']:.2f} (Unrealized: ₹{unrealized:+.2f})")
    print(f"{'=' * 72}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Beginner Paper Trading Bot (Simulation Only)")
    parser.add_argument("--demo", action="store_true", help="Run offline with sample price data")
    parser.add_argument("--reset", action="store_true", help="Reset virtual portfolio and trade log")
    args = parser.parse_args()

    if args.reset:
        if PORTFOLIO_FILE.exists():
            PORTFOLIO_FILE.unlink()
        if TRADES_CSV_FILE.exists():
            TRADES_CSV_FILE.unlink()
        print(f"Virtual portfolio reset to ₹{STARTING_CASH_INR:,.2f}.")
        return

    run_paper_trader(demo=args.demo)


if __name__ == "__main__":
    main()