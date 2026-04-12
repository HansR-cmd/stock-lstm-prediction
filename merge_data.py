# import pandas as pd
# import yfinance as yf
# from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# # Fetch stock data
# data = yf.download("AAPL", period="1y")

# # Fix columns if needed
# if isinstance(data.columns, pd.MultiIndex):
#     data.columns = data.columns.get_level_values(0)

# data = data[['Close']]
# data = data.reset_index()

# # Create sentiment dataset
# news_data = pd.DataFrame({
#     'Date': data['Date'].head(5),
#     'Headline': [
#         'Apple performs strongly',
#         'Apple faces issues',
#         'Market uncertain for Apple',
#         'Apple growth expected',
#         'Apple under pressure'
#     ]
# })

# # Sentiment
# analyzer = SentimentIntensityAnalyzer()

# news_data['Sentiment'] = news_data['Headline'].apply(
#     lambda x: analyzer.polarity_scores(x)['compound']
# )

# print(news_data)
# def get_merged_data():
#     return merged_df

import pandas as pd
import yfinance as yf
from sentiment import get_sentiment

def get_merged_data():

    # STEP 1: Fetch stock data
    data = yf.download("AAPL", period="1y")

    # STEP 2: Flatten MultiIndex if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # STEP 3: Reset index
    data.reset_index(inplace=True)

    # STEP 4: Get sentiment data
    sentiment_df = get_sentiment()

    # STEP 5: Ensure Date format matches
    data['Date'] = pd.to_datetime(data['Date'])
    sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])

    # STEP 6: Merge
    merged = pd.merge(data, sentiment_df, on='Date', how='left')

    # STEP 7: Fill missing sentiment
    merged['Sentiment'] = merged['Sentiment'].fillna(0)

    return merged