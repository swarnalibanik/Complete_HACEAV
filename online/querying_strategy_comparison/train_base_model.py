import os
import pandas as pd
import numpy as np
import time
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def create_dataset(dataset, look_back=3):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)

def train_base_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "base_training_data_30users_flags12.csv")
    model_save_path = os.path.join(base_dir, "haceav_base_model.h5")

    print(f"Loading base dataset from: {csv_path}")
    data = pd.read_csv(csv_path)
    print(f"Dataset shape: {data.shape}")

    target_features = [
        'Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
        'valence_acc_video', 'arousal_acc_video',
        'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL',
        'probe_HH', 'probe_HL', 'probe_LH', 'probe_LL'
    ]
    training_data = data[target_features].values

    look_back = 3
    trainX, trainY = create_dataset(training_data, look_back)
    trainX = trainX.astype('float32')
    trainY = trainY.astype('float32')

    print(f"Sequences shape: trainX={trainX.shape}, trainY={trainY.shape}")
    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]

    model = Sequential([
        LSTM(50, input_shape=(n_timesteps, n_features)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(4, activation='softmax')
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(),
        metrics=['accuracy']
    )

    print("Training base model for 70 epochs (batch_size=8)...")
    start_t = time.time()
    model.fit(trainX, trainY, epochs=70, batch_size=8, verbose=1)
    end_t = time.time()
    print(f"Training completed in {end_t - start_t:.2f} seconds.")

    model.save(model_save_path)
    print(f"Base model saved successfully at: {model_save_path}")

if __name__ == "__main__":
    train_base_model()

