"""
bot_detector.py — Round 4+ Named Trader Analysis
─────────────────────────────────────────────────
Analyses trader names from Round 4 data to identify:
  • Informed traders (buys that predict price up, sells that predict price down)
  • Market makers (balanced buy/sell, captures spread)
  • Directional bots (only buy or only sell)
  • Counterparty relationships (who trades with whom)
  • Per-product role breakdown

Usage:
    python bot_detector.py trades_round_4_day_1.csv prices_round_4_day_1.csv
    python bot_detector.py trades_round_4_day_*.csv prices_round_4_day_*.csv

Pass multiple files — they'll be concatenated automatically.
"""

import pandas as pd
import numpy as np
import sys
import os
from collections import defaultdict


def load_multi(filepaths, sep=';'):
    """Load and concatenate multiple CSVs, adding day from filename."""
    dfs = []
    for fp in filepaths:
        df = pd.read_csv(fp, sep=sep)
        # Try to extract day from filename
        basename = os.path.basename(fp)
        for part in basename.replace('.csv', '').split('_'):
            if part.isdigit():
                df['_file_day'] = int(part)
                break
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def detect_informed(trades, prices, product, trader, direction):
    """Check if a trader's trades predict future price moves."""
    p_prices = prices[prices['product'] == product][['day', 'timestamp', 'mid_price']].copy()
    if len(p_prices) == 0:
        return None
    p_prices = p_prices.set_index(['day', 'timestamp']).sort_index()

    if direction == 'buy':
        t_trades = trades[(trades['buyer'] == trader) & (trades['symbol'] == product)]
    else:
        t_trades = trades[(trades['seller'] == trader) & (trades['symbol'] == product)]

    if len(t_trades) == 0:
        return None

    rets = {500: [], 1000: [], 2000: [], 5000: []}
    for _, t in t_trades.iterrows():
        d = t.get('day', t.get('_file_day', 0))
        ts = t['timestamp']
        try:
            current = p_prices.loc[(d, ts), 'mid_price']
            if hasattr(current, 'iloc'):
                current = current.iloc[0]
        except KeyError:
            continue

        for horizon in rets:
            try:
                future = p_prices.loc[(d, ts + horizon), 'mid_price']
                if hasattr(future, 'iloc'):
                    future = future.iloc[0]
                ret = future - current
                if direction == 'sell':
                    ret = -ret  # positive = sell was correct
                rets[horizon].append(ret)
            except KeyError:
                pass

    if not rets[1000]:
        return None

    result = {'n': len(t_trades)}
    for h in rets:
        if rets[h]:
            arr = np.array(rets[h])
            result[f'ret_{h}'] = arr.mean()
            result[f'win_{h}'] = (arr > 0).mean()
        else:
            result[f'ret_{h}'] = None
            result[f'win_{h}'] = None
    return result


def analyse(trade_files, price_files):
    trades = load_multi(trade_files)
    trades.columns = trades.columns.str.strip()

    prices = None
    if price_files:
        prices = load_multi(price_files)
        prices.columns = prices.columns.str.strip()

    # Ensure day column
    if 'day' not in trades.columns and '_file_day' in trades.columns:
        trades['day'] = trades['_file_day']

    all_traders = sorted(set(trades['buyer'].dropna().unique()) |
                         set(trades['seller'].dropna().unique()))
    products = sorted(trades['symbol'].unique())

    print(f"\n{'='*70}")
    print(f"  BOT DETECTOR — Round 4 Named Trader Analysis")
    print(f"{'='*70}")
    print(f"  Traders: {all_traders}")
    print(f"  Products: {products}")
    print(f"  Total trades: {len(trades)}")

    # ── PER-TRADER OVERVIEW ──
    print(f"\n{'─'*70}")
    print(f"  TRADER OVERVIEW")
    print(f"{'─'*70}")

    for trader in all_traders:
        buys = trades[trades['buyer'] == trader]
        sells = trades[trades['seller'] == trader]
        total = len(buys) + len(sells)

        buy_products = sorted(buys['symbol'].unique()) if len(buys) > 0 else []
        sell_products = sorted(sells['symbol'].unique()) if len(sells) > 0 else []

        # Classify trader
        if len(sells) == 0:
            role = "BUYER ONLY"
        elif len(buys) == 0:
            role = "SELLER ONLY"
        elif len(buys) > 3 * len(sells):
            role = "HEAVY BUYER"
        elif len(sells) > 3 * len(buys):
            role = "HEAVY SELLER"
        else:
            role = "BALANCED (MM?)"

        print(f"\n  {trader}  [{role}]  ({total} trades)")
        print(f"    Buys:  {len(buys):>5}  products: {buy_products}")
        print(f"    Sells: {len(sells):>5}  products: {sell_products}")

        if len(buys) > 0:
            qty_str = f"mean={buys['quantity'].mean():.1f}, mode={buys['quantity'].mode().values}"
            print(f"    Buy qty:  {qty_str}")
        if len(sells) > 0:
            qty_str = f"mean={sells['quantity'].mean():.1f}, mode={sells['quantity'].mode().values}"
            print(f"    Sell qty: {qty_str}")

    # ── PER-PRODUCT ANALYSIS ──
    print(f"\n{'─'*70}")
    print(f"  PER-PRODUCT TRADER ROLES")
    print(f"{'─'*70}")

    for product in products:
        pt = trades[trades['symbol'] == product]
        print(f"\n  {product} ({len(pt)} trades)")

        prod_traders = sorted(set(pt['buyer'].dropna().unique()) |
                              set(pt['seller'].dropna().unique()))

        for trader in prod_traders:
            buys = pt[pt['buyer'] == trader]
            sells = pt[pt['seller'] == trader]
            net = len(buys) - len(sells)

            buy_avg = buys['price'].mean() if len(buys) > 0 else 0
            sell_avg = sells['price'].mean() if len(sells) > 0 else 0
            edge = sell_avg - buy_avg if len(buys) > 0 and len(sells) > 0 else 0

            direction = "BUY" if net > 5 else "SELL" if net < -5 else "NEUTRAL"
            print(f"    {trader}: buys={len(buys):>4}, sells={len(sells):>4}, "
                  f"net={net:>+5} [{direction}]"
                  f"{'  spread_edge=' + f'{edge:.1f}' if edge != 0 else ''}")

    # ── COUNTERPARTY ANALYSIS ──
    print(f"\n{'─'*70}")
    print(f"  COUNTERPARTY MATRIX (who trades with whom)")
    print(f"{'─'*70}")

    for product in products:
        pt = trades[trades['symbol'] == product]
        pairs = pt.groupby(['buyer', 'seller']).agg(
            count=('quantity', 'size'),
            total_qty=('quantity', 'sum'),
            avg_price=('price', 'mean')
        ).reset_index()

        if len(pairs) > 0:
            print(f"\n  {product}:")
            for _, row in pairs.sort_values('count', ascending=False).iterrows():
                print(f"    {row['buyer']} ← {row['seller']}: "
                      f"{int(row['count'])} trades, "
                      f"qty={int(row['total_qty'])}, "
                      f"avg_px={row['avg_price']:.1f}")

    # ── INFORMED TRADER DETECTION (requires price data) ──
    if prices is not None:
        print(f"\n{'─'*70}")
        print(f"  INFORMED TRADER DETECTION (forward return analysis)")
        print(f"{'─'*70}")
        print(f"  (Positive ret = trader's direction was correct)")

        for product in products:
            if product.startswith('VEV'):
                continue  # Skip options — use underlying for signal

            print(f"\n  {product}:")
            pt = trades[trades['symbol'] == product]
            prod_traders = sorted(set(pt['buyer'].dropna().unique()) |
                                  set(pt['seller'].dropna().unique()))

            results = []
            for trader in prod_traders:
                for direction in ['buy', 'sell']:
                    r = detect_informed(trades, prices, product, trader, direction)
                    if r and r['n'] >= 5:
                        results.append((trader, direction, r))

            # Sort by signal strength (win rate at 1000 ticks)
            results.sort(key=lambda x: x[2].get('win_1000', 0) or 0, reverse=True)

            for trader, direction, r in results:
                win = r.get('win_1000', 0)
                ret = r.get('ret_1000', 0)
                tag = ""
                if win and win > 0.65 and r['n'] >= 10:
                    tag = " *** INFORMED"
                elif win and win > 0.55 and r['n'] >= 20:
                    tag = " * EDGE"
                elif win and win < 0.40:
                    tag = " (adverse-selected)"

                win_str = f"{win*100:.0f}%" if win else "N/A"
                ret_str = f"{ret:+.2f}" if ret else "N/A"
                print(f"    {trader} {direction.upper():>4}: "
                      f"n={r['n']:>4}, "
                      f"win@1k={win_str:>5}, "
                      f"ret@1k={ret_str:>7}"
                      f"{tag}")

    # ── TIMING ANALYSIS ──
    print(f"\n{'─'*70}")
    print(f"  TRADE TIMING PATTERNS")
    print(f"{'─'*70}")

    for trader in all_traders:
        t_trades = trades[(trades['buyer'] == trader) | (trades['seller'] == trader)]
        if len(t_trades) < 5:
            continue
        gaps = t_trades.sort_values('timestamp')['timestamp'].diff().dropna()
        if len(gaps) > 0:
            cv = gaps.std() / gaps.mean() if gaps.mean() > 0 else 0
            regularity = "REGULAR (bot)" if cv < 0.5 else "IRREGULAR (informed?)" if cv > 1.5 else "MIXED"
            print(f"  {trader}: avg_gap={gaps.mean():.0f}, CV={cv:.2f} [{regularity}]")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python bot_detector.py trades*.csv [prices*.csv]")
        print("  Pass trade files first, then price files.")
        sys.exit(1)

    trade_files = [f for f in sys.argv[1:] if 'trades' in f.lower()]
    price_files = [f for f in sys.argv[1:] if 'prices' in f.lower()]

    if not trade_files:
        print("Error: no trade files found. Files must contain 'trades' in name.")
        sys.exit(1)

    analyse(trade_files, price_files)