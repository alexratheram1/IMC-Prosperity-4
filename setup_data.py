"""
setup_data.py — Prepare Round 4 data for prosperity4btest
─────────────────────────────────────────────────────────
The backtester expects files named day_0, day_1, day_2 with
integer prices and day column starting from 0.

Usage:
    python setup_data.py

Looks for trades_round_4_day_*.csv and prices_round_4_day_*.csv
in the current directory, then creates data/round4/ with fixed files.
"""

import os
import glob
import shutil

def setup():
    # Find source files
    price_files = sorted(glob.glob("prices_round_4_day_*.csv"))
    trade_files = sorted(glob.glob("trades_round_4_day_*.csv"))

    if not price_files:
        print("No prices_round_4_day_*.csv files found in current directory.")
        print("Run this script from the folder containing your Round 4 CSVs.")
        return

    print(f"Found {len(price_files)} price files and {len(trade_files)} trade files")

    # Create output directory
    out_dir = os.path.join("data", "round4")
    os.makedirs(out_dir, exist_ok=True)

    # Determine day offset (files might be day_1,2,3 — need day_0,1,2)
    # Extract day numbers from filenames
    days = []
    for f in price_files:
        # prices_round_4_day_X.csv
        parts = f.replace('.csv', '').split('_')
        day_num = int(parts[-1])
        days.append(day_num)

    min_day = min(days)
    offset = min_day  # subtract this to get 0-indexed

    print(f"Source days: {days}, offset: {offset} (subtracting to get 0-indexed)")

    for src in price_files:
        parts = src.replace('.csv', '').split('_')
        old_day = int(parts[-1])
        new_day = old_day - offset

        dst = os.path.join(out_dir, f"prices_round_4_day_{new_day}.csv")
        print(f"  {src} -> {dst}")

        # Read, fix day column and convert floats to ints
        with open(src, 'r') as f:
            header = f.readline().strip()
            lines_out = [header]
            for line in f:
                parts = line.strip().split(';')
                if len(parts) < 2:
                    continue
                # Fix day column (index 0)
                parts[0] = str(new_day)
                # Fix float values to int
                fixed = []
                for i, val in enumerate(parts):
                    if i == 2:  # product column — keep as string
                        fixed.append(val)
                    elif val == '' or val == 'nan':
                        fixed.append('')
                    else:
                        try:
                            fixed.append(str(int(float(val))))
                        except ValueError:
                            fixed.append(val)
                lines_out.append(';'.join(fixed))

        with open(dst, 'w') as f:
            f.write('\n'.join(lines_out) + '\n')

    for src in trade_files:
        parts = src.replace('.csv', '').split('_')
        old_day = int(parts[-1])
        new_day = old_day - offset

        dst = os.path.join(out_dir, f"trades_round_4_day_{new_day}.csv")
        print(f"  {src} -> {dst}")
        shutil.copy2(src, dst)

    print(f"\nDone! Data ready in {os.path.abspath(out_dir)}")
    print(f"\nRun backtester with:")
    print(f"  prosperity4btest cli trader_round4.py 4 --data ./data --merge-pnl")
    print(f"\nRun param search with:")
    print(f"  python param_search.py trader_round4.py --data ./data")


if __name__ == "__main__":
    setup()
