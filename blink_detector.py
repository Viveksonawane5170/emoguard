# blink_detector.py

import time
import cv2
import numpy as np
import mediapipe as mp

from config import EAR_THRESHOLD, DROWSY_SECONDS, BLINK_CONSEC_FRAMES

class BlinkDetector:
    """
    Blink & drowsiness detection using MediaPipe FaceMesh.
    Calculates EAR (Eye Aspect Ratio) for both eyes.
    """

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.blink_count = 0
        self.consec_frames = 0
        self.eye_closed_start = None
        self.is_drowsy_flag = False

        # MediaPipe eye landmarks (stable)
        # Left eye
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        # Right eye
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def _euclidean(self, p1, p2):
        return np.linalg.norm(p1 - p2)

    def _calculate_ear(self, landmarks, eye_indices):
        """
        EAR formula:
        (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
        """
        p1 = landmarks[eye_indices[0]]
        p2 = landmarks[eye_indices[1]]
        p3 = landmarks[eye_indices[2]]
        p4 = landmarks[eye_indices[3]]
        p5 = landmarks[eye_indices[4]]
        p6 = landmarks[eye_indices[5]]

        v1 = self._euclidean(p2, p6)
        v2 = self._euclidean(p3, p5)
        h = self._euclidean(p1, p4)

        if h == 0:
            return 0.0

        ear = (v1 + v2) / (2.0 * h)
        return ear

    def process(self, frame):
        """
        Returns: blink_count, drowsy(bool), ear_value
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            self.eye_closed_start = None
            self.is_drowsy_flag = False
            return self.blink_count, False, 0.0

        h, w, _ = frame.shape
        face_landmarks = results.multi_face_landmarks[0]

        landmarks = np.array([
            [lm.x * w, lm.y * h] for lm in face_landmarks.landmark
        ], dtype=np.float32)

        left_ear = self._calculate_ear(landmarks, self.LEFT_EYE)
        right_ear = self._calculate_ear(landmarks, self.RIGHT_EYE)
        ear = (left_ear + right_ear) / 2.0

        # Blink detection
        if ear < EAR_THRESHOLD:
            self.consec_frames += 1

            # Start drowsy timer
            if self.eye_closed_start is None:
                self.eye_closed_start = time.time()

            # Drowsiness check
            elapsed = time.time() - self.eye_closed_start
            self.is_drowsy_flag = elapsed >= DROWSY_SECONDS

        else:
            # Eye open => blink if enough frames were closed
            if self.consec_frames >= BLINK_CONSEC_FRAMES:
                self.blink_count += 1

            self.consec_frames = 0
            self.eye_closed_start = None
            self.is_drowsy_flag = False

        return self.blink_count, self.is_drowsy_flag, float(ear)
