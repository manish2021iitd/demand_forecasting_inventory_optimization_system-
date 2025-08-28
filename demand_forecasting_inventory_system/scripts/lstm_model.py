
import os
import numpy as np

def build_lstm_model(input_shape, units=64, dropout=0.2):
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        model = Sequential()
        model.add(LSTM(units, input_shape=input_shape, return_sequences=False))
        model.add(Dropout(dropout))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
    except Exception as e:
        raise RuntimeError("TensorFlow/Keras is required to build the LSTM model.") from e

def save_keras_model(model, path):
    model.save(path)

def load_keras_model(path):
    try:
        from tensorflow.keras.models import load_model
        return load_model(path)
    except Exception as e:
        raise RuntimeError("TensorFlow/Keras is required to load the model.") from e
