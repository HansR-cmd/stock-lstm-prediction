# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.preprocessing import MinMaxScaler

# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Bidirectional

# import yfinance as yf


# # STEP 1: Fetch recent data

# data = yf.download("AAPL", period="1y")

# data = data[['Close']]

# dates = data.index


# # STEP 2: Plot data

# plt.figure(figsize=(10, 5))
# plt.plot(data['Close'])
# plt.title("Apple Stock Close Price (Recent 1 Year)")
# plt.xlabel("Date")
# plt.ylabel("Close Price")
# plt.show()


# # STEP 3: Scaling

# scaler = MinMaxScaler(feature_range=(0, 1))
# scaled_data = scaler.fit_transform(data[['Close']])


# # STEP 4: Create sequences

# X = []
# y = []

# for i in range(60, len(scaled_data)):
#     X.append(scaled_data[i-60:i, 0])
#     y.append(scaled_data[i, 0])

# X = np.array(X)
# y = np.array(y)

# # Reshape
# X = np.reshape(X, (X.shape[0], X.shape[1], 1))


# # STEP 5: Train-test split

# train_size = int(len(X) * 0.8)

# X_train = X[:train_size]
# y_train = y[:train_size]

# X_test = X[train_size:]
# y_test = y[train_size:]

# test_dates = dates[60 + train_size:] 


# # STEP 6: Build BiLSTM model

# model = Sequential()

# model.add(Bidirectional(LSTM(50, return_sequences=True), input_shape=(X.shape[1], 1)))
# model.add(Bidirectional(LSTM(50)))
# model.add(Dense(1))

# model.compile(optimizer='adam', loss='mean_squared_error')

# print(model.summary())


# # STEP 7: Train

# model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1)


# # STEP 8: Prediction

# predicted_prices = model.predict(X_test)

# predicted_prices_real = scaler.inverse_transform(predicted_prices)
# y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1))

# from sklearn.metrics import mean_absolute_error, mean_squared_error
# import numpy as np

# mae = mean_absolute_error(y_test_real, predicted_prices_real)
# mse = mean_squared_error(y_test_real, predicted_prices_real)
# rmse = np.sqrt(mse)

# print("\nModel Evaluation:")
# print("MAE :", mae)
# print("MSE :", mse)
# print("RMSE:", rmse)


# # STEP 9: Plot

# plt.figure(figsize=(12, 6))

# plt.plot(test_dates, y_test_real, label='Actual')
# plt.plot(test_dates, predicted_prices_real, label='Predicted')

# plt.title('BiLSTM Prediction vs Actual')
# plt.xlabel('Date')
# plt.ylabel('Price')
# plt.legend()
# plt.xticks(rotation=45)
# plt.show()

# def train_bilstm(data):
#     return model, predictions

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional

def train_bilstm(data):

    # -------------------------------
    # SCALE
    # -------------------------------
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    # -------------------------------
    # CREATE SEQUENCES
    # -------------------------------
    X, y = [], []
    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i-60:i])
        y.append(scaled_data[i, 3])  # Close index

    X = np.array(X)
    y = np.array(y)

    # -------------------------------
    # SPLIT
    # -------------------------------
    train_size = int(len(X) * 0.8)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test  = X[train_size:]
    y_test  = y[train_size:]

    # -------------------------------
    # MODEL
    # -------------------------------
    model = Sequential()
    model.add(Bidirectional(LSTM(50, return_sequences=True),
                            input_shape=(X.shape[1], X.shape[2])))
    model.add(Bidirectional(LSTM(50)))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

    # -------------------------------
    # TEST PREDICTION (for RMSE)
    # -------------------------------
    preds = model.predict(X_test)

    # =====================================================
    # 🔥 ADD THIS BLOCK → FUTURE FORECASTING (5 days)
    # =====================================================

    last_60_days = scaled_data[-60:]
    future_predictions = []

    for _ in range(5):
        X_input = last_60_days.reshape(1, 60, scaled_data.shape[1])
        pred = model.predict(X_input)

        future_predictions.append(pred[0][0])

        # update only Close column (index 3)
        next_row = last_60_days[-1].copy()
        next_row[3] = pred[0][0]

        last_60_days = np.vstack((last_60_days[1:], next_row))

    # -------------------------------
    # INVERSE SCALE FUTURE
    # -------------------------------
    future_predictions = np.array(future_predictions).reshape(-1, 1)

    temp = np.zeros((len(future_predictions), scaled_data.shape[1]))
    temp[:, 3] = future_predictions[:, 0]

    future_prices = scaler.inverse_transform(temp)[:, 3]

    # -------------------------------
    # RETURN EVERYTHING
    # -------------------------------
    return preds, y_test, scaler, future_prices

