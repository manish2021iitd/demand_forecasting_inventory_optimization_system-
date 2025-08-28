
import pandas as pd

def load_data(path="data/walmart_demo.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    return df

def prepare_monthly_series(df, sku):
    sub = df[df["sku"]==sku].copy()
    # ensure continuous monthly index
    sub = sub.set_index("date").resample("MS").sum().reset_index()
    sub.rename(columns={"sales":"y","date":"ds"}, inplace=True)
    return sub

if __name__ == "__main__":
    df = load_data()
    print("SKUs available:", df['sku'].unique())
    print("Sample:")
    print(df.head())
