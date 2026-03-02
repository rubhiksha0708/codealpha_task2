
import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split

DATA_PATH = "speech_emotions/"

emotions = ["happy", "sad", "angry", "neutral"]

X = []
y = []

def extract_features(file):
    audio, sr = librosa.load(file, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc

for emotion in emotions:
    folder = os.path.join(DATA_PATH, emotion)
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        X.append(extract_features(path))
        y.append(emotion)

X = np.array(X)
y = np.array(y)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = tf.keras.Sequential([
    tf.keras.layers.Reshape((40,1), input_shape=(40,)),
    tf.keras.layers.Conv1D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(emotions), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)
