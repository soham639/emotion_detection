import numpy as np
import cv2
from tensorflow.keras.models import load_model


model = load_model("model/fer_model.hdf5", compile=False)

emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

def predict_emotion(face):

    face = cv2.resize(face, (64, 64))
    face = face.astype("float32") / 255.0
    face = np.reshape(face, (1, 64, 64, 1))

    prediction = model.predict(face, verbose=0)
    emotion_index = np.argmax(prediction)

    return emotion_labels[emotion_index], float(np.max(prediction))