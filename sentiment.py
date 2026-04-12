# import pandas as pd
# from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# # STEP 1: Create dummy dataset
# news_data = pd.DataFrame({
#     'Date': data['Date'].head(5),  # match stock dates
#     'Headline': [
#         'Apple performs strongly',
#         'Apple faces issues',
#         'Market uncertain for Apple',
#         'Apple growth expected',
#         'Apple under pressure'
#     ]
# })

# # STEP 2: Initialize analyzer
# analyzer = SentimentIntensityAnalyzer()

# # STEP 3: Apply sentiment
# news_data['Sentiment'] = news_data['Headline'].apply(
#     lambda x: analyzer.polarity_scores(x)['compound']
# )

# # STEP 4: Print result
# print(news_data)
# # returns dataframe with Date + Sentiment
# def get_sentiment():
#     return sentiment_df

import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def get_sentiment():

    # Get recent stock dates
    data = yf.download("AAPL", period="1y")
    data.reset_index(inplace=True)

    # Dummy headlines mapped to dates
    news_data = pd.DataFrame({
        'Date': data['Date'],
        'Headline': ['Apple news'] * len(data)
    })

    analyzer = SentimentIntensityAnalyzer()

    news_data['Sentiment'] = news_data['Headline'].apply(
        lambda x: analyzer.polarity_scores(x)['compound']
    )

    sentiment_df = news_data[['Date', 'Sentiment']]

    return sentiment_df