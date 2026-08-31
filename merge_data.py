import pandas as pd
import yfinance as yf
from sentiment import get_sentiment_data   # ✅ FIXED
def get_merged_data():

    # STEP 1: Fetch stock data
    data = yf.download("AAPL", period="3y")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.reset_index(inplace=True)

    # STEP 2: Sentiment
    sentiment_df = get_sentiment_data()

    data['Date'] = pd.to_datetime(data['Date'])
    sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])

    merged = pd.merge(data, sentiment_df, on='Date', how='left')
    merged['Sentiment'] = merged['Sentiment'].fillna(0)

    # =========================
    # INDICATORS (INSIDE FUNCTION)
    # =========================

    merged['Return'] = merged['Close'].pct_change()

    # RSI
    delta = merged['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-6)
    merged['RSI'] = 100 - (100 / (1 + rs))

    # Moving averages
    merged['MA50'] = merged['Close'].rolling(50).mean()
    merged['MA200'] = merged['Close'].rolling(200).mean()

    # ATR
    merged['H-L'] = merged['High'] - merged['Low']
    merged['H-C'] = (merged['High'] - merged['Close'].shift()).abs()
    merged['L-C'] = (merged['Low'] - merged['Close'].shift()).abs()

    merged['TR'] = merged[['H-L', 'H-C', 'L-C']].max(axis=1)
    merged['ATR'] = merged['TR'].rolling(14).mean()

    # Clean NaNs
    merged = merged.dropna().reset_index(drop=True)

    # ✅ RETURN MUST BE INDENTED
    return merged

