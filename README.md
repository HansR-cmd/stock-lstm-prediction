# 📈 Stock Market Analysis using LSTM

This project implements a Long Short-Term Memory (LSTM) neural network to analyze and predict stock closing prices using historical time-series data.

## 🔍 Project Overview
- Dataset: Historical stock data (Yahoo Finance)
- Model: LSTM (Recurrent Neural Network)
- Input: Last 60 days closing prices
- Output: Next day closing price
- Frameworks: TensorFlow, Keras

## ⚙️ Tech Stack
- Python 3.11
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- TensorFlow / Keras
- yfinance

## 🧠 Workflow
1. Data collection using Yahoo Finance
2. Data preprocessing and scaling
3. Sequence generation for LSTM
4. Model training
5. Testing on unseen data
6. Visualization of actual vs predicted prices

## 📊 Result
The model successfully captures the overall trend of stock prices on unseen test data, although short-term volatility is smoothed.

## 🚀 Future Improvements
- Add Open, High, Low, Volume features
- Predict multi-day prices
- Add validation metrics
- Improve trading profitability logic

## 📁 How to Run
```bash
pip install -r requirements.txt
python main.py
