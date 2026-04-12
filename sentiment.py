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
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def get_sentiment_data(ticker="AAPL", period="1y"):
    
    # Step 1: Download stock data
    stock_data = yf.download(ticker, period=period)
    stock_data.reset_index(inplace=True)

    # Step 2: Simulated headlines (placeholder)
    sample_news = [
        "Apple stock surges after strong quarterly earnings",
        "Apple faces regulatory pressure in Europe",
        "Investors optimistic about Apple's AI strategy",
        "Apple reports decline in iPhone sales",
        "Market reacts positively to Apple product launch",
    ]

    news_data = pd.DataFrame({
        'Date': stock_data['Date'],
        'Headline': [sample_news[i % len(sample_news)] for i in range(len(stock_data))]
    })

    # Step 3: Sentiment Analysis
    analyzer = SentimentIntensityAnalyzer()

    news_data['Sentiment'] = news_data['Headline'].apply(
        lambda x: analyzer.polarity_scores(x)['compound']
    )

    # Step 4: Aggregate per day
    sentiment_df = news_data.groupby('Date')['Sentiment'].mean().reset_index()

    return sentiment_df


# -------------------------------
# RUN FILE DIRECTLY
# -------------------------------
if __name__ == "__main__":
    
    sentiment_df = get_sentiment_data()

    print("\nSentiment Data Preview:\n")
    print(sentiment_df.head())

    print("\nBasic Stats:\n")
    print(sentiment_df['Sentiment'].describe())

    # -------------------------------
    # EXTRA: Visualization (IMPORTANT)
    # -------------------------------
    plt.figure(figsize=(10,5))
    plt.plot(sentiment_df['Date'], sentiment_df['Sentiment'])
    plt.title("Sentiment Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sentiment Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()