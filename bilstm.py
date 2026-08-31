import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional


def train_bilstm(data):

    # -------------------------------
    # HANDLE INPUT TYPE
    # -------------------------------
    if hasattr(data, "dropna"):  # pandas DataFrame
        data = data.dropna().values
    else:  # numpy
        data = np.array(data)

    # remove NaNs if any
    data = data[~np.isnan(data).any(axis=1)]

    # -------------------------------
    # SAFETY CHECK
    # -------------------------------
    if len(data) < 100:
        raise ValueError("Not enough data after cleaning. Need at least 100 rows.")

    # -------------------------------
    # SCALE
    # -------------------------------
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data).astype(np.float32)

    raw_data = data.astype(np.float32)

    # -------------------------------
    # CREATE SEQUENCES
    # -------------------------------
    X, y, X_raw = [], [], []

    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i-60:i])
        y.append(scaled_data[i, 0])  # Close index
        X_raw.append(raw_data[i-60:i])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    X_raw = np.array(X_raw, dtype=np.float32)

    # -------------------------------
    # SPLIT
    # -------------------------------
    train_size = int(len(X) * 0.8)

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test  = X[train_size:]
    y_test  = y[train_size:]

    X_raw_train = X_raw[:train_size]

    # -------------------------------
    # MODEL
    # -------------------------------
    model = Sequential([
        Bidirectional(LSTM(50, return_sequences=True),
                      input_shape=(X.shape[1], X.shape[2])),
        Bidirectional(LSTM(50)),
        Dense(1)
    ])

    optimizer = tf.keras.optimizers.Adam()

    # -------------------------------
    # SEMANTIC LOSS
    # -------------------------------
    def semantic_loss(x_raw, y_pred):

        last = x_raw[:, -1, :]

        close = last[:, 0]

        # SAFETY: if features missing, skip semantic
        if last.shape[1] < 7:
            return tf.constant(0.0, dtype=tf.float32)

        rsi   = last[:, 3]
        ma50  = last[:, 4]
        ma200 = last[:, 5]
        atr   = last[:, 6]

        pred_return = (y_pred[:, 0] - close) / (close + 1e-6)

        loss = 0.0

        loss += tf.reduce_mean(
            tf.where(rsi > 70, tf.nn.relu(pred_return), 0.0)
        )

        loss += tf.reduce_mean(
            tf.where(rsi < 30, tf.nn.relu(-pred_return), 0.0)
        )

        bullish = tf.cast(ma50 > ma200, tf.float32)
        loss += tf.reduce_mean(bullish * tf.nn.relu(-pred_return))

        loss += tf.reduce_mean(
            tf.nn.relu(tf.abs(pred_return) - 0.02 * atr)
        )

        return loss

    # -------------------------------
    # TRAINING
    # -------------------------------
    dataset = tf.data.Dataset.from_tensor_slices(
        (X_train, y_train, X_raw_train)
    ).batch(32)

    for epoch in range(5):
        epoch_loss = 0

        for batch_x, batch_y, batch_raw in dataset:
            batch_x = tf.cast(batch_x, tf.float32)
            batch_y = tf.cast(batch_y, tf.float32)
            batch_raw = tf.cast(batch_raw, tf.float32)

            with tf.GradientTape() as tape:
                preds = model(batch_x, training=True)

                mse = tf.reduce_mean(tf.square(batch_y - preds))
                sem = semantic_loss(batch_raw, preds)

                loss = mse + 0.01 * sem

            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            epoch_loss += loss.numpy()

        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

    # -------------------------------
    # TEST PREDICTION
    # -------------------------------
    preds = model.predict(X_test)

    # -------------------------------
    # FUTURE FORECAST
    # -------------------------------
    last_60_days = scaled_data[-60:]
    last_60_raw  = raw_data[-60:]

    future_predictions = []

    for _ in range(5):
        X_input = last_60_days.reshape(1, 60, scaled_data.shape[1])
        pred = model.predict(X_input)

        future_predictions.append(pred[0][0])

        next_scaled = last_60_days[-1].copy()
        next_scaled[0] = pred[0][0]

        next_raw = last_60_raw[-1].copy()
        next_raw[0] = pred[0][0]

        last_60_days = np.vstack((last_60_days[1:], next_scaled))
        last_60_raw  = np.vstack((last_60_raw[1:], next_raw))

    # -------------------------------
    # INVERSE SCALE
    # -------------------------------
    future_predictions = np.array(future_predictions).reshape(-1, 1)

    temp = np.zeros((len(future_predictions), scaled_data.shape[1]))
    temp[:, 0] = future_predictions[:, 0]

    future_prices = scaler.inverse_transform(temp)[:, 0]

    return preds, y_test, scaler, future_prices