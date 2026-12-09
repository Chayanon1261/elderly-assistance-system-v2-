"""Alert manager: Thai voice alert, beep fallback, snapshot, rolling video clip, CSV log, and webhooks."""

from __future__ import annotations

import csv
import ctypes
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

import cv2
import numpy as np

import config

try:
    import winsound
except ImportError:
    winsound = None

try:
    import requests
except ImportError:
    requests = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None


VOICE_PHRASES: Dict[str, str] = {
    "fall": "แจ้งเตือนฉุกเฉิน ตรวจพบการหกล้ม กำลังส่งแจ้งเตือนไปยังผู้ดูแล",
    "sos": "แจ้งเตือนฉุกเฉิน ตรวจพบสัญญาณขอความช่วยเหลือ กำลังส่งแจ้งเตือนไปยังผู้ดูแล",
    "inactivity": "แจ้งเตือน ผู้สูงอายุไม่มีการเคลื่อนไหวนานผิดปกติ กรุณาตรวจสอบ",
    "zone_exit": "แจ้งเตือน ผู้สูงอายุออกจากพื้นที่ปลอดภัย กรุณาตรวจสอบ",
}


class AlertManager:
    """Handles Thai voice alerts, snapshots, event video clips, CSV logs, and webhooks."""

    def __init__(
        self,
        sound_enabled: bool = config.SOUND_ENABLED,
        voice_enabled: bool = config.VOICE_ALERT_ENABLED,
        clip_enabled: bool = config.CLIP_RECORDING_ENABLED,
    ) -> None:
        self.sound_enabled = sound_enabled
        self.voice_enabled = voice_enabled
        self.clip_enabled = clip_enabled

        self._last_alert_time: Dict[str, float] = {}
        self._last_audio_time = 0.0
        self._audio_lock = threading.Lock()

        # Rolling pre-event frame buffer for video clip recording
        self._pre_max_frames = max(12, int(config.CLIP_PRE_SECONDS * config.CLIP_FPS))
        self._post_target_frames = max(12, int(config.CLIP_POST_SECONDS * config.CLIP_FPS))
        self._frame_buffer: Deque[np.ndarray] = deque(maxlen=self._pre_max_frames)
        self._last_buffer_ts = 0.0
        self._min_buffer_interval = 1.0 / max(config.CLIP_FPS, 1.0)

        # Active post-event clip capture state
        self._recording_active = False
        self._recording_frames: List[np.ndarray] = []
        self._recording_meta: Optional[Dict[str, str]] = None
        self._post_frames_collected = 0
        self._last_clip_path: Optional[str] = None

        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
        os.makedirs(config.CLIP_DIR, exist_ok=True)
        os.makedirs(config.VOICE_DIR, exist_ok=True)
        log_dir = os.path.dirname(config.EVENT_LOG_PATH)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self._ensure_csv_header()

    @property
    def is_recording_clip(self) -> bool:
        return self._recording_active

    def _ensure_csv_header(self) -> None:
        if not os.path.exists(config.EVENT_LOG_PATH):
            with open(config.EVENT_LOG_PATH, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "event_type", "person_id", "details", "snapshot_path"])

    def _resize_for_clip(self, frame: np.ndarray, max_width: int = 640) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= max_width:
            return frame.copy()
        scale = max_width / float(w)
        new_h = int(h * scale) // 2 * 2
        new_w = max_width // 2 * 2
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def push_frame(self, frame: np.ndarray) -> Optional[str]:
        """Feed each rendered frame into the rolling buffer & active clip recorder.

        Returns the saved clip path once a clip finishes writing (or None).
        """
        if not self.clip_enabled:
            return None

        now = time.time()
        if (now - self._last_buffer_ts) < self._min_buffer_interval:
            return None
        self._last_buffer_ts = now

        small = self._resize_for_clip(frame)
        self._frame_buffer.append(small)

        if self._recording_active:
            self._recording_frames.append(small)
            self._post_frames_collected += 1
            if self._post_frames_collected >= self._post_target_frames:
                frames_to_save = list(self._recording_frames)
                meta = self._recording_meta or {"event_type": "EVENT", "message": "Event clip"}
                self._recording_active = False
                self._recording_frames = []
                self._recording_meta = None
                self._post_frames_collected = 0
                return self._save_and_send_clip_async(frames_to_save, meta["event_type"], meta["message"])

        return None

    def trigger_alert(
        self,
        event_type: str,
        person_id: int,
        details: str,
        frame: np.ndarray,
        is_emergency: bool = True,
    ) -> Optional[str]:
        """Trigger Thai voice/beep, save snapshot, start video clip, log CSV, and send webhooks."""
        now = time.time()

        # Audible alert (Thai voice or beep fallback)
        audio_interval = 4.5 if self.voice_enabled else (1.5 if is_emergency else 4.0)
        if self.sound_enabled and (now - self._last_audio_time) >= audio_interval:
            self._last_audio_time = now
            if self.voice_enabled:
                self._play_voice_async(event_type=event_type, is_emergency=is_emergency)
            else:
                self._play_beep_async(is_emergency=is_emergency)

        # Cooldown for saving snapshots, recording clips, and sending online alerts
        cooldown_key = f"{event_type}_{person_id}"
        last_time = self._last_alert_time.get(cooldown_key, 0.0)
        if (now - last_time) < config.ALERT_COOLDOWN_SECONDS:
            return None

        self._last_alert_time[cooldown_key] = now
        snapshot_path = self.save_snapshot(frame, prefix=event_type.lower())
        self._log_event(event_type, person_id, details, snapshot_path)

        who = f"Person #{person_id}" if person_id > 0 else "Safe Zone"
        message = f"🚨 **[Elderly Assistance] {event_type}** ({who}) — {details}"
        self._send_photo_webhooks_async(message, snapshot_path)

        # Start recording post-event video clip (including pre-event buffer)
        if self.clip_enabled and not self._recording_active:
            self._recording_active = True
            self._recording_frames = list(self._frame_buffer)
            self._post_frames_collected = 0
            self._recording_meta = {
                "event_type": event_type,
                "message": f"🎥 **Video Clip ({event_type})** — {who}: {details}",
            }

        return snapshot_path

    def save_snapshot(self, frame: np.ndarray, prefix: str = "manual") -> str:
        """Save annotated frame to logs/snapshots and return the file path."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_prefix = "".join(c if c.isalnum() or c == "_" else "_" for c in prefix)
        filename = f"{ts}_{safe_prefix}.jpg"
        path = os.path.join(config.SNAPSHOT_DIR, filename)
        cv2.imwrite(path, frame)
        return path

    def _save_and_send_clip_async(
        self, frames: List[np.ndarray], event_type: str, message: str
    ) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_prefix = "".join(c if c.isalnum() or c == "_" else "_" for c in event_type.lower())
        clip_path = os.path.join(config.CLIP_DIR, f"{ts}_{safe_prefix}.mp4")
        self._last_clip_path = clip_path

        def _worker() -> None:
            if not frames:
                return
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(clip_path, fourcc, config.CLIP_FPS, (w, h))
            try:
                for f in frames:
                    if f.shape[0] != h or f.shape[1] != w:
                        f = cv2.resize(f, (w, h))
                    writer.write(f)
            finally:
                writer.release()

            print(f"[INFO] Event video clip saved: {clip_path}")
            self._send_video_webhooks(message, clip_path)

        threading.Thread(target=_worker, daemon=True).start()
        return clip_path

    def _log_event(self, event_type: str, person_id: int, details: str, snapshot_path: str) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        with open(config.EVENT_LOG_PATH, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts, event_type, person_id, details, snapshot_path])

    def _ensure_voice_file(self, key: str) -> Optional[str]:
        path = os.path.abspath(os.path.join(config.VOICE_DIR, f"{key}.mp3"))
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
        phrase = VOICE_PHRASES.get(key)
        if gTTS is not None and phrase:
            try:
                gTTS(text=phrase, lang="th").save(path)
                return path
            except Exception:
                return None
        return None

    def _play_mp3_windows(self, path: str) -> bool:
        """Play an MP3 synchronously on Windows via native winmm MCI (no extra libraries)."""
        if not sys.platform.startswith("win"):
            return False
        mci = ctypes.windll.winmm.mciSendStringW
        alias = f"elderly_voice_{int(time.time() * 1000) % 100000}"
        err = mci(f'open "{path}" type mpegvideo alias {alias}', None, 0, None)
        if err != 0:
            return False
        try:
            mci(f"play {alias} wait", None, 0, None)
            return True
        finally:
            mci(f"close {alias}", None, 0, None)

    def _play_voice_async(self, event_type: str, is_emergency: bool) -> None:
        key = event_type.lower()
        if key not in VOICE_PHRASES:
            key = "fall" if is_emergency else "inactivity"

        def _speak() -> None:
            if not self._audio_lock.acquire(blocking=False):
                return
            try:
                mp3_path = self._ensure_voice_file(key)
                if mp3_path and self._play_mp3_windows(mp3_path):
                    return
                # Fallback to beep if voice file/playback is unavailable
                if winsound is not None:
                    if is_emergency:
                        winsound.Beep(1400, 180)
                        time.sleep(0.06)
                        winsound.Beep(1000, 220)
                    else:
                        winsound.Beep(880, 150)
            except Exception:
                pass
            finally:
                self._audio_lock.release()

        threading.Thread(target=_speak, daemon=True).start()

    def _play_beep_async(self, is_emergency: bool) -> None:
        if winsound is None:
            return

        def _beep() -> None:
            if not self._audio_lock.acquire(blocking=False):
                return
            try:
                if is_emergency:
                    winsound.Beep(1400, 180)
                    time.sleep(0.06)
                    winsound.Beep(1000, 220)
                else:
                    winsound.Beep(880, 150)
            except RuntimeError:
                pass
            finally:
                self._audio_lock.release()

        threading.Thread(target=_beep, daemon=True).start()

    def _send_photo_webhooks_async(self, message: str, snapshot_path: str) -> None:
        if requests is None:
            return
        if not config.DISCORD_WEBHOOK_URL and not (config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID):
            return

        def _send() -> None:
            if config.DISCORD_WEBHOOK_URL:
                try:
                    with open(snapshot_path, "rb") as img:
                        requests.post(
                            config.DISCORD_WEBHOOK_URL,
                            data={"content": message},
                            files={"file": (os.path.basename(snapshot_path), img, "image/jpeg")},
                            timeout=8,
                        )
                except Exception:
                    pass

            if config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID:
                try:
                    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendPhoto"
                    with open(snapshot_path, "rb") as img:
                        requests.post(
                            url,
                            data={"chat_id": config.TELEGRAM_CHAT_ID, "caption": message},
                            files={"photo": img},
                            timeout=8,
                        )
                except Exception:
                    pass

        threading.Thread(target=_send, daemon=True).start()

    def _send_video_webhooks(self, message: str, clip_path: str) -> None:
        if requests is None or not os.path.exists(clip_path):
            return
        if not config.DISCORD_WEBHOOK_URL and not (config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID):
            return

        if config.DISCORD_WEBHOOK_URL:
            try:
                with open(clip_path, "rb") as vid:
                    requests.post(
                        config.DISCORD_WEBHOOK_URL,
                        data={"content": message},
                        files={"file": (os.path.basename(clip_path), vid, "video/mp4")},
                        timeout=20,
                    )
            except Exception:
                pass

        if config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID:
            try:
                url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendVideo"
                with open(clip_path, "rb") as vid:
                    requests.post(
                        url,
                        data={"chat_id": config.TELEGRAM_CHAT_ID, "caption": message},
                        files={"video": vid},
                        timeout=20,
                    )
            except Exception:
                pass
