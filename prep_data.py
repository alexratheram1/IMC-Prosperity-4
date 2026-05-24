import pandas as pd
import os
import sys
import glob

NAME_MAP = {
    "EMERALDS": "RAINFOREST_RESIN",
    "TOMATOES": "KELP",
    "ASH_COATED_OSMIUM":    "SQUID_INK",
    "INTARIAN_PEPPER_ROOT": "KELP",
}

def prep_round(round_folder):
    files = glob.glob(f"custom_data/{round_folder}/*.csv")
    
    if not files:
        print(f"No CSV files found in custom_data/{round_folder}/")
        return

    for filepath in files:
        df = pd.read_csv(filepath, sep=';', dtype=str)
        df.columns = df.columns.str.strip()

        if 'product' in df.columns:
            df['product'] = df['product'].replace(NAME_MAP)

        if 'symbol' in df.columns:
            df['symbol'] = df['symbol'].replace(NAME_MAP)

        # convert float price/volume columns to int strings
        int_cols = ['bid_price_1', 'bid_volume_1', 'bid_price_2', 'bid_volume_2',
                    'bid_price_3', 'bid_volume_3', 'ask_price_1', 'ask_volume_1',
                    'ask_price_2', 'ask_volume_2', 'ask_price_3', 'ask_volume_3']

        for col in int_cols:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: str(int(float(x))) if str(x).strip() not in ('', 'nan') else ''
                )

        # write to temp then rename to ensure it saves
        tmp = filepath + '.tmp'
        df.to_csv(tmp, sep=';', index=False)
        os.replace(tmp, filepath)
        print(f"Saved: {filepath}")

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "round0"
    prep_round(folder)