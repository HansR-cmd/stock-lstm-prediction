import pandas as pd
import yfinance as yf
from sentiment import get_sentiment_data   # ✅ FIXED


def get_merged_data():

    # STEP 1: Fetch stock data
    data = yf.download("AAPL", period="1y")

    # STEP 2: Flatten MultiIndex if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # STEP 3: Reset index
    data.reset_index(inplace=True)

    # STEP 4: Get sentiment data
    sentiment_df = get_sentiment_data()   

    # STEP 5: Ensure Date format matches
    data['Date'] = pd.to_datetime(data['Date'])
    sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])

    # STEP 6: Merge
    merged = pd.merge(data, sentiment_df, on='Date', how='left')

    # STEP 7: Fill missing sentiment
    merged['Sentiment'] = merged['Sentiment'].fillna(0)

    return merged