"""
param_search.py — Round 4 Parameter Optimisation
─────────────────────────────────────────────────
Grid search over key parameters for trader_round4.py.
Uses prosperity4btest programmatically.

Usage:
    python param_search.py trader_round4.py
    python param_search.py trader_round4.py --data ./data
    python param_search.py trader_round4.py --round 3
"""

import subprocess
import sys
import os
import re
import tempfile
import itertools
import argparse


def find_data_dir():
    """Auto-detect data directory containing round4/ folder."""
    candidates = [
        os.path.join(os.getcwd(), "data"),
        os.path.join(os.getcwd(), ".."),
        os.getcwd(),
        os.path.join(os.path.dirname(__file__), "data"),
    ]
    for c in candidates:
        r4 = os.path.join(c, "round4")
        if os.path.isdir(r4):
            return os.path.abspath(c)
    return None


def run_backtest(trader_path, round_num, data_dir=None):
    """Run backtester and return total PnL."""
    cmd = ["prosperity4btest", "cli", trader_path, str(round_num),
           "--no-out", "--no-progress", "--merge-pnl"]

    if data_dir:
        cmd.extend(["--data", data_dir])

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180
        )

        if result.returncode != 0:
            # Show error for debugging
            stderr = result.stderr.strip()
            stdout = result.stdout.strip()
            if "no data found" in stdout.lower() or "no data found" in stderr.lower():
                print(f"\n  ERROR: No data found for round {round_num}.")
                if data_dir:
                    print(f"  Looked in: {data_dir}/round{round_num}/")
                else:
                    print(f"  No --data dir specified and backtester has no bundled round {round_num} data.")
                print(f"  Create a data/round{round_num}/ folder with prices and trades CSVs.")
                print(f"  Files should be named: prices_round_{round_num}_day_0.csv etc.")
                return None

            # Other errors
            err_msg = stderr[-200:] if stderr else stdout[-200:]
            print(f"\n  ERROR running backtester: {err_msg}")
            return None

        output = result.stdout
        lines = output.strip().split('\n')
        for line in reversed(lines):
            m = re.search(r'Total profit:\s*([-\d,]+)', line)
            if m:
                return int(m.group(1).replace(',', ''))

        print(f"\n  WARNING: Backtester ran but no 'Total profit' found in output.")
        print(f"  Last 5 lines: {lines[-5:]}")
        return None

    except FileNotFoundError:
        print("\n  ERROR: 'prosperity4btest' not found.")
        print("  Install it: pip install -U prosperity4btest")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print("\n  WARNING: Backtest timed out (180s)")
        return None
    except Exception as e:
        print(f"\n  ERROR: {e}")
        return None


def create_variant(base_path, overrides):
    """Create a modified trader file with parameter overrides.

    overrides: dict of {product: {param: value}}
    """
    with open(base_path, 'r') as f:
        code = f.read()

    for product, params in overrides.items():
        if product.startswith('_'):
            # Global param override (e.g. _MARK67_DECAY)
            param_name = product[1:]
            code = re.sub(
                rf'{param_name}\s*=\s*[\d.]+',
                f'{param_name} = {params}',
                code
            )
            continue

        # Product param override — find the product block and replace values
        for param_name, value in params.items():
            # Strategy: find the product key, then find the param within that line/block
            # Works for both compact and multi-line formats
            pattern = rf'("{product}"[^}}]*?"{param_name}"\s*:\s*)([\d.]+)'
            code = re.sub(pattern, rf'\g<1>{value}', code)

    # Write to temp file in same directory as base (ensures imports work)
    base_dir = os.path.dirname(os.path.abspath(base_path))
    fd, path = tempfile.mkstemp(suffix='.py', prefix='trader_', dir=base_dir)
    with open(path, 'w') as f:
        f.write(code)
    os.close(fd)
    return path


def search_product(base_path, round_num, data_dir, product, param_grid):
    """Grid search over a single product's parameters."""
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))

    results = []
    best_pnl = None
    best_params = None

    print(f"\n  Searching {product}: {len(combos)} combinations")
    print(f"  Params: {keys}")

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        overrides = {product: params}
        variant_path = create_variant(base_path, overrides)

        try:
            pnl = run_backtest(variant_path, round_num, data_dir)
        finally:
            try:
                os.unlink(variant_path)
            except:
                pass

        if pnl is not None:
            results.append((params, pnl))
            if best_pnl is None or pnl > best_pnl:
                best_pnl = pnl
                best_params = params

        pnl_str = f"{pnl:>+8,}" if pnl is not None else "  FAILED"
        best_str = f"{best_pnl:>+8,}" if best_pnl else "N/A"
        print(f"    [{i+1}/{len(combos)}] {params} -> {pnl_str}  (best: {best_str})")

    return results, best_params, best_pnl


def main():
    parser = argparse.ArgumentParser(description="Param search for Prosperity 4 trader")
    parser.add_argument("trader", help="Path to trader .py file")
    parser.add_argument("--data", help="Path to data directory (auto-detected if not set)")
    parser.add_argument("--round", type=int, default=4, help="Round number (default: 4)")
    parser.add_argument("--quick", action="store_true", help="Quick search (fewer combos)")
    args = parser.parse_args()

    base_path = args.trader
    round_num = args.round
    data_dir = args.data or find_data_dir()

    if not os.path.isfile(base_path):
        print(f"Error: trader file not found: {base_path}")
        sys.exit(1)

    print("=" * 60)
    print("  PARAM SEARCH — Round", round_num)
    print("=" * 60)
    if data_dir:
        print(f"  Data dir: {data_dir}")
    else:
        print(f"  Data dir: using backtester bundled data")

    # ── Baseline ──
    print(f"\n  Running baseline...")
    baseline = run_backtest(base_path, round_num, data_dir)
    if baseline is None:
        print("\n  FATAL: Baseline backtest failed. Fix the trader/data first.")
        sys.exit(1)

    print(f"  Baseline PnL: {baseline:>+8,}")

    # ── Define grids ──
    if args.quick:
        hp_grid = {"spread": [6, 7, 8], "passive_size": [10, 20], "skew_factor": [3, 5]}
        ve_grid = {"skew_factor": [4, 8, 12], "spread": [1, 2]}
        v4_grid = {"spread": [6, 8, 10], "passive_size": [6, 8]}
    else:
        hp_grid = {"spread": [5, 6, 7, 8], "passive_size": [10, 15, 20], "skew_factor": [1, 3, 5]}
        ve_grid = {"passive_size": [5, 10, 15], "skew_factor": [4, 8, 12], "spread": [1, 2, 3]}
        v4_grid = {"spread": [4, 6, 8, 10], "passive_size": [4, 8, 12]}

    # ── HYDROGEL ──
    print(f"\n{'─'*60}")
    print(f"  HYDROGEL_PACK optimisation")
    print(f"{'─'*60}")
    hp_results, hp_best, hp_pnl = search_product(
        base_path, round_num, data_dir, "HYDROGEL_PACK", hp_grid)

    # ── VE ──
    print(f"\n{'─'*60}")
    print(f"  VELVETFRUIT_EXTRACT optimisation")
    print(f"{'─'*60}")
    ve_results, ve_best, ve_pnl = search_product(
        base_path, round_num, data_dir, "VELVETFRUIT_EXTRACT", ve_grid)

    # ── VEV_4000 ──
    print(f"\n{'─'*60}")
    print(f"  VEV_4000 optimisation")
    print(f"{'─'*60}")
    v4_results, v4_best, v4_pnl = search_product(
        base_path, round_num, data_dir, "VEV_4000", v4_grid)

    # ── SUMMARY ──
    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  Baseline: {baseline:>+8,}")
    print()

    for name, best, pnl in [("HYDROGEL", hp_best, hp_pnl),
                              ("VE", ve_best, ve_pnl),
                              ("VEV_4000", v4_best, v4_pnl)]:
        if pnl is not None:
            delta = pnl - baseline
            print(f"  {name:>10} best: {best} -> {pnl:>+8,} ({delta:>+6,} vs baseline)")
        else:
            print(f"  {name:>10} best: FAILED")

    # ── Combined best ──
    print(f"\n  Applying all best params together...")
    combined = {}
    if hp_best: combined["HYDROGEL_PACK"] = hp_best
    if ve_best: combined["VELVETFRUIT_EXTRACT"] = ve_best
    if v4_best: combined["VEV_4000"] = v4_best

    if combined:
        variant_path = create_variant(base_path, combined)
        try:
            combined_pnl = run_backtest(variant_path, round_num, data_dir)
        finally:
            try:
                os.unlink(variant_path)
            except:
                pass
        if combined_pnl is not None:
            print(f"  Combined PnL: {combined_pnl:>+8,} ({combined_pnl-baseline:>+6,} vs baseline)")
        else:
            print(f"  Combined: FAILED")

    # ── Top 5 per product ──
    for name, results in [("HYDROGEL", hp_results), ("VE", ve_results), ("VEV_4000", v4_results)]:
        if results:
            results.sort(key=lambda x: x[1], reverse=True)
            print(f"\n  Top 5 {name}:")
            for params, pnl in results[:5]:
                print(f"    {params} -> {pnl:>+8,}")


if __name__ == "__main__":
    main()