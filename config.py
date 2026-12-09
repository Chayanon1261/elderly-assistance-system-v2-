"""Configuration for Elderly Assistance System (PC Webcam + YOLO-Pose + OpenCV)."""

import os


def _load_dotenv(env_path: str = ".env") -> None:
    """Load key=value pairs from .env into os.environ without extra dependencies."""
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# ============================================================
# Camera Settings
# ============================================================
# 0 = default PC webcam, 1 = external USB webcam
# You can also pass a video file path (e.g., "demo.mp4")
# or an ESP32-CAM stream URL (e.g., "http://192.168.1.100:81/stream")
CAMERA_SOURCE = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_TITLE = "Elderly Assistance System (YOLO-Pose + OpenCV)"

# ============================================================
# YOLO-Pose Model Settings
# ============================================================
MODEL_NAME = "yolo11n-pose.pt"
CONF_THRESHOLD = 0.45
KEYPOINT_CONF_THRESHOLD = 0.35

# ============================================================
# Detection Thresholds (Tuned for live demo & real use)
# ============================================================
# 1. Fall Detection
FALL_ASPECT_RATIO = 1.15         # bbox width / height ratio
FALL_TORSO_ANGLE_DEG = 50.0      # torso angle from vertical (degrees)
FALL_CONFIRM_SECONDS = 2.5       # stay in fallen posture to confirm (reduces false alarms)

# 2. SOS Hand-Raise Gesture (both hands raised above head)
SOS_CONFIRM_SECONDS = 2.0        # hold both hands up for 2 seconds

# 3. Inactivity / Stillness Monitoring
INACTIVITY_ENABLED = True
INACTIVITY_SECONDS = 20.0        # demo-friendly (set to 60-300 for real deployment)
INACTIVITY_MOVEMENT_PX = 18.0    # minimum movement to reset stillness timer

# 4. Safe Zone / Bed Exit Monitoring
SAFE_ZONE_ENABLED = True
# Default normalized safe zone rectangle: (x1, y1, x2, y2) in [0.0 .. 1.0]
# Tip: You can also click & drag on the video window to redraw the Safe Zone live!
SAFE_ZONE_NORM = (0.15, 0.14, 0.85, 0.90)
ZONE_EXIT_SECONDS = 5.0          # seconds outside / absent from zone before alert

# ============================================================
# Alert, Voice, Video Clip & Logging Settings
# ============================================================
SOUND_ENABLED = True
VOICE_ALERT_ENABLED = True       # Thai voice alert (falls back to beep if unavailable)
VOICE_DIR = os.path.join("assets", "voices")
ALERT_COOLDOWN_SECONDS = 8.0     # seconds between snapshots / webhooks per alert type
SNAPSHOT_DIR = os.path.join("logs", "snapshots")
CLIP_DIR = os.path.join("logs", "clips")
EVENT_LOG_PATH = os.path.join("logs", "events.csv")

# Event Video Clip Recorder (rolling pre-event + post-event buffer)
CLIP_RECORDING_ENABLED = True
CLIP_PRE_SECONDS = 3.0           # seconds recorded BEFORE alert
CLIP_POST_SECONDS = 4.0          # seconds recorded AFTER alert (total ~7s clip)
CLIP_FPS = 12.0                  # output MP4 playback FPS

# Optional Online Notifications (leave blank if not needed)
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
