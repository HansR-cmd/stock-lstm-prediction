📈 Hybrid Stock Price Prediction using BiLSTM + Sentiment + Semantic Loss

A deep learning-based stock prediction system that combines:

📊 Time-series modeling (BiLSTM)
📰 Market sentiment (news-based features)
🧠 Domain-aware semantic loss constraints
🔗 Ensemble learning for improved robustness
🚀 Overview

Most stock prediction models rely purely on historical price data.
This project extends that by incorporating:

Technical indicators (RSI, MA, ATR)
Sentiment signals from news
Custom loss functions enforcing financial logic

The result is a hybrid intelligent forecasting pipeline that is more aligned with real market behavior.

🧠 Core Innovations
1. 🔁 Bidirectional LSTM (BiLSTM)
Learns temporal dependencies in both directions
Captures short-term and long-term patterns
2. 📰 Sentiment Integration
News/text is converted into sentiment scores
Merged with price + technical indicators
Acts as an external signal influencing predictions
3. 🧠 Semantic Loss (Key Feature)

Unlike standard models, this system enforces market logic constraints:

Overbought (RSI > 70) → discourages upward predictions
Oversold (RSI < 30) → discourages downward predictions
Moving average trend consistency
Volatility constraint using ATR

This prevents unrealistic predictions.

4. 🔗 Dual Model + Ensemble

Two models are trained:

Model 1 → Price-only features
Model 2 → Price + Sentiment + Indicators

Final prediction:

Final = 0.5 * Model1 + 0.5 * Model2
5. 🔮 Multi-step Forecasting
Predicts next 5 future timesteps
Uses recursive sequence updating
🏗️ Project Structure
stock_lstm_project/
│
├── bilstm.py          # BiLSTM + Semantic Loss model
├── sentiment.py       # Sentiment extraction logic
├── merge_data.py      # Merge price + sentiment + indicators
├── main.py            # Training + evaluation + plotting
├── requirements.txt
└── README.md
⚙️ Tech Stack
Python
NumPy, Pandas
TensorFlow / Keras
Scikit-learn
Matplotlib
yFinance
🔄 Pipeline
Fetch stock data (yFinance)
Compute technical indicators:
RSI
Moving Averages (MA50, MA200)
ATR
Extract sentiment scores
Merge all features
Normalize data
Create time sequences (window = 60)
Train BiLSTM with semantic loss
Generate predictions
Ensemble results
Forecast future prices
📊 Output
Actual vs Predicted price plot
Ensemble predictions
5-step future forecast
RMSE evaluation
📉 Example Behavior
Model predictions are smoother and more stable
Avoids unrealistic spikes
Responds slightly to trend + sentiment shifts
⚠️ Limitations
Predictions lag during sharp market moves
Sentiment quality depends on data source
No real-time streaming (batch-based)
Simplified sentiment (can be improved)
🔧 Future Improvements
🔥 Real-time news scraping (NewsAPI, Twitter/X)
🧠 Transformer-based sentiment (BERT/FinBERT)
📊 Attention-based LSTM
📈 Multi-stock generalization
🌐 Web dashboard (Streamlit / Flask)
▶️ How to Run
pip install -r requirements.txt
python main.py
📌 Notes

This is not a trading system.
It is an experimental ML framework demonstrating:

Hybrid modeling
Feature fusion
Domain-aware loss design
👨‍💻 Author

Hansraj Jaiswal

⭐ What Makes This Project Different

Most student projects:

Use plain LSTM
Ignore market constraints
No real feature engineering

This project:

Uses BiLSTM + Semantic Loss
Combines price + sentiment + indicators
Implements ensemble forecasting