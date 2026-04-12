# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.preprocessing import MinMaxScaler

# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense

# import yfinance as yf
# data = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

# print(data.head())
# data = data[['Close']]

# print("Filtered data:")
# print(data.head())

# plt.figure(figsize=(10, 5))
# plt.plot(data['Close'])
# plt.title("Apple Stock Close Price (2015–2024)")
# plt.xlabel("Date")
# plt.ylabel("Close Price")
# plt.show()

# scaler = MinMaxScaler(feature_range=(0, 1))
# scaled_data = scaler.fit_transform(data[['Close']])

# print("Scaled data (first 5 rows):")
# print(scaled_data[:5])

# X = []
# y = []

# for i in range(60, len(scaled_data)):
#     X.append(scaled_data[i-60:i, 0])  # last 60 days
#     y.append(scaled_data[i, 0])       # next day price

# X = np.array(X)
# y = np.array(y)

# print("X shape:", X.shape)
# print("y shape:", y.shape)

# # Reshape X for LSTM (samples, time steps, features)
# X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# print("Reshaped X shape:", X.shape)

# # Split data into training and testing sets (time-based split)
# train_size = int(len(X) * 0.8)

# X_train = X[:train_size]
# y_train = y[:train_size]

# X_test = X[train_size:]
# y_test = y[train_size:]

# print("Training samples:", X_train.shape)
# print("Testing samples:", X_test.shape)


# # Build the LSTM model
# model = Sequential()

# model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
# model.add(LSTM(units=50))
# model.add(Dense(1))

# model.compile(optimizer='adam', loss='mean_squared_error')

# print(model.summary())

# #Train model
# model.fit(
#     X_train, y_train,
#     epochs=10,
#     batch_size=32,
#     verbose=1
# )

# # Make predictions on test data
# predicted_prices = model.predict(X_test)

# print("Predicted prices (scaled):")
# print(predicted_prices[:5])

# # Inverse transform predicted prices to original scale
# predicted_prices_real = scaler.inverse_transform(predicted_prices)

# # Inverse transform actual prices
# y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1))

# print("Predicted prices (real):")
# print(predicted_prices_real[:5])

# print("Actual prices (real):")
# print(y_test_real[:5])

# # Plot actual vs predicted prices
# plt.figure(figsize=(12, 6))
# plt.plot(y_test_real, color='blue', label='Actual Closing Price')
# plt.plot(predicted_prices_real, color='red', label='Predicted Closing Price')

# plt.title('Actual vs Predicted Closing Price (Test Data)')
# plt.xlabel('Time')
# plt.ylabel('Stock Price')
# plt.legend()
# plt.show()

import numpy as np
from merge_data import get_merged_data
from bilstm import train_bilstm

# STEP 1: Get merged data
df = get_merged_data()

# Price-only data
price_data = df[['Open', 'High', 'Low', 'Close', 'Volume']]

# Price + sentiment
merged_data = df[['Open', 'High', 'Low', 'Close', 'Volume', 'Sentiment']]

# STEP 2: Train both models
pred1, y_test1, scaler1, future1 = train_bilstm(price_data)
pred2, y_test2, scaler2, future2 = train_bilstm(merged_data)

# STEP 3: Inverse scaling (only Close column)

def invert(pred, scaler, n_features):
    temp = np.zeros((len(pred), n_features))
    temp[:, 3] = pred[:, 0]
    return scaler.inverse_transform(temp)[:, 3]

pred1_real = invert(pred1, scaler1, 5)
pred2_real = invert(pred2, scaler2, 6)

# Align y_test
y_test_real = invert(y_test1.reshape(-1,1), scaler1, 5)

# STEP 4: Ensemble
final_pred = 0.5 * pred1_real + 0.5 * pred2_real

# STEP 5: Evaluation
from sklearn.metrics import mean_squared_error
import numpy as np

rmse = np.sqrt(mean_squared_error(y_test_real, final_pred))
print("Final RMSE:", rmse)

print("\nFuture Prediction (Price Model):", future1)
print("Future Prediction (Merged Model):", future2)

final_future = 0.5 * future1 + 0.5 * future2
print("\nFinal Future Prediction (Ensemble):", final_future)

import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# STEP 1: Inverse scale predictions
# -------------------------------
def invert(pred, scaler, n_features):
    temp = np.zeros((len(pred), n_features))
    temp[:, 3] = pred[:, 0]
    return scaler.inverse_transform(temp)[:, 3]

pred1_real = invert(pred1, scaler1, 5)
pred2_real = invert(pred2, scaler2, 6)

y_test_real = invert(y_test1.reshape(-1,1), scaler1, 5)

# Ensemble prediction
final_pred = 0.5 * pred1_real + 0.5 * pred2_real

# -------------------------------
# STEP 2: Plot
# -------------------------------
plt.figure(figsize=(12,6))

# Actual
plt.plot(y_test_real, label="Actual Price")

# Predictions
plt.plot(final_pred, label="Predicted Price (Ensemble)")

# -------------------------------
# STEP 3: Future Forecast Plot
# -------------------------------
future_x = np.arange(len(y_test_real), len(y_test_real) + len(final_future))

plt.plot(future_x, final_future, label="Future Prediction", linestyle='dashed')

# -------------------------------
# Labels
# -------------------------------
plt.title("Stock Price Prediction vs Actual + Future Forecast")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()

plt.show()