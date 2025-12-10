from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
import yfinance as yf
import pandas as pd
from joblib import load

# --- FastAPI app ---
app = FastAPI()

# --- CORS: allow calls from your frontend (file://, http://127.0.0.1 etc.) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # for local dev: allow all origins
    allow_credentials=True,
    allow_methods=["*"],        # allow GET, POST, OPTIONS, etc.
    allow_headers=["*"],
)

# --- Load trained model ---
model = load("model.pkl")


class StockRequest(BaseModel):
    ticker: str
    position: str  # "none" or "holding"


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df["Return"] = df["Close"].pct_change()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["Volatility"] = df["Return"].rolling(10).std()
    df = df.dropna()
    return df


# Explicit handler for OPTIONS /predict (for preflight)
@app.options("/predict")
async def options_predict():
    return Response(status_code=200)


@app.post("/predict")
async def predict(req: StockRequest):
    ticker = req.ticker.upper()

    # Download recent data for the requested ticker
    data = yf.download(ticker, period="6mo")
    if data.empty:
        return {
            "ticker": ticker,
            "signal": "UNKNOWN",
            "confidence": 0.0,
            "error": "No market data for this ticker.",
        }

    df = create_features(data)

    X = df[["Return", "MA10", "MA50", "Volatility"]].tail(1)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][pred]

    # pred == 1 → model thinks next day up, pred == 0 → next day down
    if pred == 1:
        if req.position == "holding":
            signal = "HOLD"
        else:
            signal = "BUY"
    else:
        if req.position == "holding":
            signal = "SELL"
        else:
            signal = "WAIT"

    return {
        "ticker": ticker,
        "signal": signal,
        "confidence": round(float(prob), 3),
    }
