


import time
import cv2
from flask import Flask, render_template, Response, jsonify

from emotion_detector import EmotionDetector
from blink_detector import BlinkDetector
from api_handler import send_alert
from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    ALERT_COOLDOWN_SECONDS
)

app = Flask(__name__)

# Initialize detectors
emotion_detector = EmotionDetector()
blink_detector = BlinkDetector()

# Camera
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

latest_stats = {
    "emotion": "neutral",
    "blink_count": 0,
    "ear": 0.0,
    "drowsy": False,
    "alert_sent": False,
    "message": "System running ✅"
}

last_alert_time = 0


@app.route("/")
def index():
    return render_template("index.html")


def generate_frames():
    global last_alert_time, latest_stats

    while True:
        success, frame = cap.read()
        if not success:
            latest_stats["message"] = "❌ Camera not working"
            break

        frame = cv2.flip(frame, 1)

        # Emotion prediction + face box
        emotion, face_box = emotion_detector.predict(frame)

        # Blink + drowsiness detection
        blink_count, drowsy, ear = blink_detector.process(frame)

        # Overlay UI
        cv2.putText(frame, f"Emotion: {emotion}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(frame, f"Blinks: {blink_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.putText(frame, f"EAR: {ear:.3f}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

        if drowsy:
            cv2.putText(frame, "DROWSINESS ALERT!", (20, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # Draw face box
        if face_box is not None:
            x, y, w, h = face_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Update stats for dashboard
        latest_stats["emotion"] = emotion
        latest_stats["blink_count"] = blink_count
        latest_stats["ear"] = ear
        latest_stats["drowsy"] = drowsy
        latest_stats["alert_sent"] = False
        latest_stats["message"] = "Monitoring..."

        # Send alert only if drowsy & cooldown passed
        now = time.time()
        if drowsy and (now - last_alert_time) > ALERT_COOLDOWN_SECONDS:
            msg = f"🚨 EmoGuard Alert!\nDrowsiness detected.\nEmotion: {emotion}\nBlinks: {blink_count}\nEAR: {ear:.3f}"
            ok = send_alert(msg)

            latest_stats["alert_sent"] = ok
            latest_stats["message"] = "🚨 Alert sent!" if ok else "⚠️ Alert failed / Telegram not set"

            last_alert_time = now

        # Encode frame to stream
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    return jsonify(latest_stats)


if __name__ == "__main__":
    print("✅ EmoGuard running on http://127.0.0.1:5000")
    app.run(debug=True)
