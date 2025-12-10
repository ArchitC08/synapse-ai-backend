import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from joblib import dump

def build_features(df):
    df["Return"] = df["Close"].pct_change()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Volatility"] = df["Return"].rolling(10).std()
    df["Signal"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df = df.dropna()
    return df

def train(ticker="RELIANCE.NS"):
    df = yf.download(ticker, period="2y")
    df = build_features(df)

    X = df[["Return", "MA10", "MA50", "Volatility"]]
    y = df["Signal"]

    model = RandomForestClassifier()
    model.fit(X, y)

    dump(model, "model.pkl")
    print("Model trained and saved as model.pkl")

if __name__ == "__main__":
    train("RELIANCE.NS")
