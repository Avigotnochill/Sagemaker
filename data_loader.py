import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df['order_ts'] = pd.to_datetime(df['order_ts'])
    return df
