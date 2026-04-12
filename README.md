# 📈 Hybrid Stock Market Prediction using BiLSTM & Sentiment Analysis

This project implements a **hybrid stock price prediction system** that combines:

* 📊 **BiLSTM (Bidirectional LSTM)** for time-series forecasting
* 📰 **Sentiment Analysis** on financial/news data
* 🔗 **Data Fusion (Ensemble Approach)** for improved prediction accuracy

---

## 🚀 Project Overview

Traditional models rely only on historical price data.
This project enhances prediction by integrating **market sentiment**, creating a more realistic and intelligent forecasting system.

---

## 🧠 Key Features

* 🔁 **BiLSTM Neural Network**

  * Captures both past and future dependencies in time-series data
* 📰 **Sentiment Analysis Module**

  * Extracts polarity from financial/news text data
* 🔗 **Hybrid Prediction Model**

  * Combines price-based and sentiment-based signals
* 📉 **Future Forecasting**

  * Predicts upcoming stock trends
* 📊 **Visualization**

  * Actual vs Predicted vs Future Forecast plots

---

## 🏗️ Project Structure

```
stock-lstm-prediction/
│
├── bilstm.py              # BiLSTM model implementation
├── sentiment.py           # Sentiment analysis logic
├── merge_data.py          # Data merging (price + sentiment)
├── main.py                # Main execution pipeline
├── requirements.txt       # Dependencies
├── README.md              # Project documentation
```

---

## ⚙️ Technologies Used

* Python
* NumPy, Pandas
* Matplotlib
* Scikit-learn
* TensorFlow / Keras
* yFinance (for stock data)

---

## 🔄 Workflow

1. Collect historical stock price data
2. Perform data preprocessing and scaling
3. Analyze sentiment from news/text data
4. Merge sentiment with stock dataset
5. Train BiLSTM model
6. Generate predictions
7. Visualize results

---

## 📊 Output

* 📉 Predicted vs Actual stock prices
* 🔮 Future forecasted values
* 📈 Enhanced predictions using hybrid model

---

## ⚠️ Limitations

* Stock market is highly volatile
* Sentiment data quality affects results
* Model performance depends on data range

---

## 📌 Future Improvements

* Use real-time news APIs
* Apply transformer-based NLP models
* Add multi-stock prediction
* Deploy as web application

---

## 👨‍💻 Author

**Hansraj Jaiswal**

---

## ⭐ Note

This project demonstrates a **real-world hybrid ML approach**, combining deep learning and NLP for financial prediction.
