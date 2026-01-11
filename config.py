# config.py

# -----------------------------
# Telegram API (Best for alerts)
# -----------------------------
TELEGRAM_BOT_TOKEN = "7959262694:AAGoB4gsPQXFQnGU7a2E63VMZ3bcgTX1edw"
TELEGRAM_CHAT_ID = "2057940125"


# -----------------------------
# Drowsiness / Blink Settings
# -----------------------------
EAR_THRESHOLD = 0.23            # Lower => eyes closed
DROWSY_SECONDS = 2.0            # Eye closed for X seconds => drowsy
BLINK_CONSEC_FRAMES = 2         # frames below EAR => blink count

# -----------------------------
# Emotion Model Settings
# -----------------------------
EMOTION_MODEL_PATH = "emotion_model.h5"
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# -----------------------------
# Alert Settings
# -----------------------------
ALERT_COOLDOWN_SECONDS = 20     # Avoid alert spam

# -----------------------------
# Camera Settings
# -----------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
