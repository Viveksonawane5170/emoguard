# emotion_detector.py

import os
import cv2
import numpy as np

from config import EMOTION_MODEL_PATH, EMOTION_LABELS

class EmotionDetector:
    """
    Emotion detector using TensorFlow/Keras model (if available).
    If model not found -> returns 'neutral' always (no crash).
    """

    def __init__(self):
        self.model = None
        self.model_loaded = False

        # Face detection (fast & stable)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # Try loading emotion model
        self._load_model()

    def _load_model(self):
        try:
            if os.path.exists(EMOTION_MODEL_PATH):
                from tensorflow.keras.models import load_model
                self.model = load_model(EMOTION_MODEL_PATH)
                self.model_loaded = True
                print("[OK] Emotion model loaded:", EMOTION_MODEL_PATH)
            else:
                print("[WARN] Emotion model not found -> Running in neutral mode")
        except Exception as e:
            print("[WARN] Emotion model load failed -> neutral mode")
            print("Reason:", e)

    def predict(self, frame):
        """
        Returns: (emotion_label, face_box)
        face_box = (x,y,w,h) or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        if len(faces) == 0:
            return "neutral", None

        # Take the largest face
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]

        # If no model -> always neutral
        if not self.model_loaded:
            return "neutral", (x, y, w, h)

        try:
            # Preprocess for model
            face_resized = cv2.resize(face_roi, (48, 48))
            face_resized = face_resized.astype("float32") / 255.0
            face_resized = np.expand_dims(face_resized, axis=-1)   # (48,48,1)
            face_resized = np.expand_dims(face_resized, axis=0)    # (1,48,48,1)

            pred = self.model.predict(face_resized, verbose=0)[0]
            emotion_idx = int(np.argmax(pred))
            emotion_label = EMOTION_LABELS[emotion_idx]
            return emotion_label, (x, y, w, h)

        except Exception as e:
            print("[WARN] Emotion prediction failed:", e)
            return "neutral", (x, y, w, h)
