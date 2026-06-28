from flask import Flask, render_template, Response, jsonify
import cv2
from emotion_model import predict_emotion
from collections import deque
import time
import sqlite3

app = Flask(__name__)

camera = cv2.VideoCapture(0)

current_emotion = "Neutral"
current_confidence = 0
current_fps = 0

emotion_history = deque(maxlen=60)

prediction_buffer = deque(maxlen=30)

calibration_start = time.time()

baseline_saved = False

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

conn = sqlite3.connect(
    "users.db",
    check_same_thread=False
)

cursor = conn.cursor()

def save_baseline(
    username,
    emotion,
    mood,
    stress
):

    cursor.execute(
        """
        INSERT INTO baseline
        (
            username,
            baseline_emotion,
            overall_mood,
            average_stress
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            username,
            emotion,
            mood,
            stress
        )
    )

    conn.commit()

def calculate_stress():

    negative_emotions = [
        "Angry",
        "Sad",
        "Fear",
        "Disgust"
    ]

    if len(emotion_history) == 0:
        return 0

    negative_count = sum(
        1 for emotion in emotion_history
        if emotion in negative_emotions
    )

    stress_score = (
        negative_count / len(emotion_history)
    ) * 100

    return round(stress_score, 2)

def stress_level(score):

    if score < 30:
        return "LOW"

    elif score < 60:
        return "MEDIUM"

    else:
        return "HIGH"

def overall_mood():

    if len(emotion_history) == 0:
        return "Neutral"

    emotion_counts = {}

    for emotion in emotion_history:

        emotion_counts[emotion] = (
            emotion_counts.get(emotion, 0) + 1
        )

    dominant_emotion = max(
        emotion_counts,
        key=emotion_counts.get
    )

    if dominant_emotion == "Happy":
        return "Positive"

    elif dominant_emotion in [
        "Sad",
        "Angry",
        "Fear",
        "Disgust"
    ]:
        return "Negative"

    else:
        return "Neutral"

def gen_frames():

    global current_emotion
    global current_confidence
    global current_fps
    global baseline_saved

    prev_time = time.time()

    while True:

        success, frame = camera.read()

        if not success:
            break

        current_time = time.time()

        fps = 1 / (current_time - prev_time)

        prev_time = current_time

        current_fps = round(fps, 2)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        gray = clahe.apply(gray)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        for (x, y, w, h) in faces:

            padding = 20

            x1 = max(x - padding, 0)
            y1 = max(y - padding, 0)

            x2 = min(
                x + w + padding,
                gray.shape[1]
            )

            y2 = min(
                y + h + padding,
                gray.shape[0]
            )

            face = gray[y1:y2, x1:x2]

            emotion, confidence = predict_emotion(face)

            if confidence < 0.45:
                emotion = "Uncertain"

            prediction_buffer.append(emotion)

            current_emotion = max(
                set(prediction_buffer),
                key=prediction_buffer.count
            )

            current_confidence = round(
                confidence * 100,
                2
            )

            emotion_history.append(current_emotion)

            elapsed_time = (
                time.time() -
                calibration_start
            )

            if (
                elapsed_time >= 30
                and not baseline_saved
            ):

                baseline_emotion = max(
                    set(emotion_history),
                    key=emotion_history.count
                )

                save_baseline(
                    "Soham",
                    baseline_emotion,
                    overall_mood(),
                    calculate_stress()
                )   

                print(
                    "Baseline Saved:",
                    baseline_emotion
                )

                baseline_saved = True

            label = (
                f"{current_emotion} "
                f"({current_confidence:.1f}%)"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"FPS: {current_fps}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        ret, buffer = cv2.imencode(
            '.jpg',
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )

@app.route('/')
def index():

    return render_template('index.html')

@app.route('/video')
def video():

    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/emotion')
def emotion():

    return jsonify({
        "emotion": current_emotion,
        "confidence": current_confidence,
        "fps": current_fps
    })

@app.route('/stress')
def stress():

    score = calculate_stress()

    return jsonify({
        "stress_score": score,
        "stress_level": stress_level(score)
    })

if __name__ == "__main__":

    app.run(debug=True)