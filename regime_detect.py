import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, acf

def analyse_product(df, product_name):
    """
    Run regime detection on a single product's price series.
    Prints a clear summary of what strategy to use.
    """
    prices = df[df['product'] == product_name]['mid_price'].dropna().values
    
    if len(prices) < 50:
        print(f"{product_name}: not enough data")
        return

    print(f"\n{'='*50}")
    print(f"  {product_name}")
    print(f"{'='*50}")

    # --- Basic stats ---
    print(f"Mean:     {np.mean(prices):.2f}")
    print(f"Std:      {np.std(prices):.2f}")
    print(f"Min:      {np.min(prices):.2f}")
    print(f"Max:      {np.max(prices):.2f}")
    print(f"Range:    {np.max(prices) - np.min(prices):.2f}")

    # --- ADF test (stationarity = mean reverting) ---
    adf_result = adfuller(prices, autolag='AIC')
    adf_pval = adf_result[1]
    stationary = adf_pval < 0.05
    print(f"\nADF p-value: {adf_pval:.4f}  →  {'STATIONARY (mean reverting)' if stationary else 'NON-STATIONARY (random walk / trend)'}")

    # --- Hurst exponent ---
    hurst = hurst_exponent(prices)
    if hurst < 0.45:
        hurst_label = "MEAN REVERTING"
    elif hurst > 0.55:
        hurst_label = "TRENDING"
    else:
        hurst_label = "RANDOM WALK"
    print(f"Hurst:       {hurst:.3f}  →  {hurst_label}")

    # --- Lag-1 autocorrelation ---
    lag1 = acf(prices, nlags=1)[1]
    print(f"Lag-1 ACF:   {lag1:.4f}  →  {'mean reversion signal' if lag1 < -0.05 else 'trending signal' if lag1 > 0.05 else 'no signal'}")

    # --- Spread analysis ---
    if 'bid_price_1' in df.columns and 'ask_price_1' in df.columns:
        prod_df = df[df['product'] == product_name]
        spreads = (prod_df['ask_price_1'] - prod_df['bid_price_1']).dropna()
        print(f"\nSpread mean: {spreads.mean():.2f}")
        print(f"Spread std:  {spreads.std():.2f}")
        print(f"Spread min:  {spreads.min():.2f}")
        print(f"Spread max:  {spreads.max():.2f}")

    # --- Volatility spikes (Squid Ink detector) ---
    diffs = np.diff(prices)
    rolling_std = pd.Series(diffs).rolling(50).std()
    spike_ratio = (rolling_std > 2 * rolling_std.mean()).sum() / len(rolling_std)
    print(f"\nVol spike ratio: {spike_ratio:.3f}  →  {'HIGH VOLATILITY / spiky (Squid Ink type)' if spike_ratio > 0.1 else 'stable volatility'}")

    # --- Final regime verdict ---
    print(f"\n>>> VERDICT:")
    if np.std(prices) < 2:
        print("    FIXED FAIR VALUE (like Resin) — use static FV market making")
    elif stationary and hurst < 0.5:
        print("    MEAN REVERTING — use market making with strong inventory skew")
    elif spike_ratio > 0.1:
        print("    VOLATILE / SPIKY (like Squid Ink) — use trend filter + spike detection")
    elif not stationary and hurst > 0.55:
        print("    TRENDING — use momentum / directional strategy")
    else:
        print("    RANDOM WALK (like Kelp) — use market making with worst bid/ask FV")


def hurst_exponent(prices, max_lag=100):
    """
    Estimate Hurst exponent via R/S analysis.
    H < 0.5 = mean reverting
    H = 0.5 = random walk  
    H > 0.5 = trending
    """
    lags = range(2, min(max_lag, len(prices) // 2))
    rs_vals = []

    for lag in lags:
        chunks = [prices[i:i+lag] for i in range(0, len(prices) - lag, lag)]
        rs_chunk = []
        for chunk in chunks:
            mean = np.mean(chunk)
            deviation = np.cumsum(chunk - mean)
            r = np.max(deviation) - np.min(deviation)
            s = np.std(chunk)
            if s > 0:
                rs_chunk.append(r / s)
        if rs_chunk:
            rs_vals.append(np.mean(rs_chunk))

    if len(rs_vals) < 2:
        return 0.5

    log_lags = np.log(list(lags)[:len(rs_vals)])
    log_rs = np.log(rs_vals)
    hurst = np.polyfit(log_lags, log_rs, 1)[0]
    return hurst


def run_analysis(filepath):
    """
    Load a Prosperity CSV and analyse all products in it.
    """
    df = pd.read_csv(filepath, sep=';')
    df.columns = df.columns.str.strip()

    products = df['product'].unique()
    print(f"Found products: {list(products)}")

    for product in products:
        analyse_product(df, product)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python regime_detect.py <path_to_csv>")
    else:
        run_analysis(sys.argv[1])