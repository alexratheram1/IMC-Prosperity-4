"""
spread_analysis.py
------------------
Run on any Prosperity prices CSV to understand order book structure.
Tells you: spread width, bot quote patterns, volume, market making viability.

Usage:
    python spread_analysis.py prices_round1_day0.csv
"""

import pandas as pd
import numpy as np
import sys


def analyse_spreads(filepath):
    df = pd.read_csv(filepath, sep=';')
    df.columns = df.columns.str.strip()

    products = df['product'].unique()
    print(f"\nFound products: {list(products)}")

    for product in products:
        p = df[df['product'] == product].copy()

        print(f"\n{'='*55}")
        print(f"  {product}")
        print(f"{'='*55}")

        # ── Spread stats ──────────────────────────────────────
        if 'bid_price_1' in p.columns and 'ask_price_1' in p.columns:
            spreads = (p['ask_price_1'] - p['bid_price_1']).dropna()
            print(f"\nSPREAD (best bid/ask):")
            print(f"  Mean:   {spreads.mean():.2f}")
            print(f"  Std:    {spreads.std():.2f}")
            print(f"  Min:    {spreads.min():.2f}")
            print(f"  Max:    {spreads.max():.2f}")
            print(f"  Median: {spreads.median():.2f}")

            # Is spread consistently tight? (bot market maker present)
            tight = (spreads <= spreads.median() * 1.1).mean()
            print(f"  Tight (≤median+10%): {tight*100:.1f}% of timestamps")
            if tight > 0.8:
                print(f"  → Persistent market maker bot detected")
                print(f"  → Penny jumping will work here")
            else:
                print(f"  → Spread is variable — quote wider for safety")

        # ── Volume stats ──────────────────────────────────────
        vol_cols = [c for c in p.columns if 'volume' in c.lower() or 'vol' in c.lower()]
        bid_vol_cols = [c for c in p.columns if 'bid_volume' in c.lower()]
        ask_vol_cols = [c for c in p.columns if 'ask_volume' in c.lower()]

        if bid_vol_cols:
            total_bid_vol = p[bid_vol_cols].fillna(0).sum(axis=1)
            total_ask_vol = p[ask_vol_cols].fillna(0).sum(axis=1)
            print(f"\nVOLUME:")
            print(f"  Avg bid depth: {total_bid_vol.mean():.1f}")
            print(f"  Avg ask depth: {total_ask_vol.mean():.1f}")
            print(f"  Avg total:     {(total_bid_vol + total_ask_vol).mean():.1f}")

        # ── Bot quote detection ───────────────────────────────
        # Look for prices that repeat suspiciously often
        if 'ask_price_1' in p.columns:
            ask_counts = p['ask_price_1'].value_counts()
            top_ask = ask_counts.head(3)
            pct = (top_ask / len(p) * 100)
            print(f"\nTOP RECURRING ASK PRICES (bot detection):")
            for price, count in top_ask.items():
                print(f"  {price:.0f}  →  {pct[price]:.1f}% of timestamps  ← BOT QUOTE" if pct[price] > 20 else f"  {price:.0f}  →  {pct[price]:.1f}% of timestamps")

        if 'bid_price_1' in p.columns:
            bid_counts = p['bid_price_1'].value_counts()
            top_bid = bid_counts.head(3)
            pct = (top_bid / len(p) * 100)
            print(f"TOP RECURRING BID PRICES (bot detection):")
            for price, count in top_bid.items():
                print(f"  {price:.0f}  →  {pct[price]:.1f}% of timestamps  ← BOT QUOTE" if pct[price] > 20 else f"  {price:.0f}  →  {pct[price]:.1f}% of timestamps")

        # ── Market making viability verdict ───────────────────
        print(f"\n>>> MARKET MAKING VERDICT:")
        if 'bid_price_1' in p.columns and 'ask_price_1' in p.columns:
            avg_spread = spreads.mean()
            if avg_spread >= 4:
                print(f"  HIGHLY VIABLE — spread of {avg_spread:.1f} gives plenty of edge")
                print(f"  Suggested quote: FV ± {max(1, int(avg_spread/4))}")
            elif avg_spread >= 2:
                print(f"  VIABLE — spread of {avg_spread:.1f}, quote tight to capture fills")
                print(f"  Suggested quote: FV ± 1")
            else:
                print(f"  TIGHT — spread of {avg_spread:.1f}, market making marginal")
                print(f"  Consider directional strategy instead")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python spread_analysis.py <path_to_prices_csv>")
    else:
        analyse_spreads(sys.argv[1])
