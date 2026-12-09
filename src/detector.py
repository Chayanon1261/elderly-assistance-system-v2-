"""Pose-based Elderly Assistance detector using YOLO-Pose and OpenCV."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

import config

# COCO 17-keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass
class ZoneStatus:
    """Status of the Safe Zone / Bed Exit monitor."""

    enabled: bool
    rect: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    person_inside: bool = False
    exit_duration: float = 0.0
    is_alert: bool = False
    label: str = "SAFE ZONE: WAITING"


@dataclass
class PersonState:
    """Tracked state for a single detected person."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    keypoints: np.ndarray  # shape (17, 3): x, y, conf
    center: Tuple[float, float]
    last_seen: float

    # Fall tracking
    fall_start_time: Optional[float] = None
    fall_duration: float = 0.0
    is_fall_confirmed: bool = False

    # SOS tracking
    sos_start_time: Optional[float] = None
    sos_duration: float = 0.0
    is_sos_confirmed: bool = False

    # Inactivity tracking
    anchor_point: Optional[Tuple[float, float]] = None
    still_since: float = field(default_factory=time.time)
    still_duration: float = 0.0
    is_inactive: bool = False

    # Diagnostic metrics for debug overlay
    aspect_ratio: float = 0.0
    torso_angle: Optional[float] = None
    posture_label: str = "NORMAL"
    alert_level: str = "NORMAL"  # NORMAL, WARNING, EMERGENCY


class ElderlyDetector:
    """Runs YOLO-Pose inference and evaluates Fall, SOS, and Inactivity events."""

    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        conf_threshold: float = config.CONF_THRESHOLD,
        kp_conf_threshold: float = config.KEYPOINT_CONF_THRESHOLD,
        inactivity_enabled: bool = config.INACTIVITY_ENABLED,
        safe_zone_enabled: bool = config.SAFE_ZONE_ENABLED,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.kp_conf_threshold = kp_conf_threshold
        self.inactivity_enabled = inactivity_enabled
        self.safe_zone_enabled = safe_zone_enabled

        self._next_track_id = 1
        self._tracks: Dict[int, PersonState] = {}
        self._track_timeout_sec = 2.0

        # Safe Zone state (stored normalized so it adapts to any frame size)
        self._zone_norm: Tuple[float, float, float, float] = config.SAFE_ZONE_NORM
        self._zone_seen_person: bool = False
        self._zone_exit_start: Optional[float] = None
        self._zone_is_alert: bool = False

    @property
    def device_label(self) -> str:
        if self.device == "cuda":
            return f"GPU ({torch.cuda.get_device_name(0)})"
        return "CPU"

    def reset_alerts(self) -> None:
        """Reset all active alert timers and states."""
        now = time.time()
        for track in self._tracks.values():
            track.fall_start_time = None
            track.fall_duration = 0.0
            track.is_fall_confirmed = False
            track.sos_start_time = None
            track.sos_duration = 0.0
            track.is_sos_confirmed = False
            track.still_since = now
            track.still_duration = 0.0
            track.is_inactive = False
            track.anchor_point = track.center
            track.posture_label = "NORMAL"
            track.alert_level = "NORMAL"
        self._zone_exit_start = None
        self._zone_is_alert = False
        self._zone_seen_person = False

    def set_safe_zone_pixels(
        self, x1: int, y1: int, x2: int, y2: int, frame_w: int, frame_h: int
    ) -> None:
        """Update Safe Zone rectangle from pixel coordinates (e.g., mouse drag)."""
        lx1, lx2 = sorted((max(0, min(frame_w, x1)), max(0, min(frame_w, x2))))
        ly1, ly2 = sorted((max(0, min(frame_h, y1)), max(0, min(frame_h, y2))))
        if (lx2 - lx1) < 40 or (ly2 - ly1) < 40:
            return
        self._zone_norm = (
            lx1 / max(frame_w, 1),
            ly1 / max(frame_h, 1),
            lx2 / max(frame_w, 1),
            ly2 / max(frame_h, 1),
        )
        self._zone_exit_start = None
        self._zone_is_alert = False

    def evaluate_safe_zone(
        self,
        persons: List[PersonState],
        frame_shape: Tuple[int, ...],
        now: Optional[float] = None,
    ) -> ZoneStatus:
        """Check whether a monitored person has left the Safe Zone."""
        h, w = frame_shape[:2]
        zx1 = int(self._zone_norm[0] * w)
        zy1 = int(self._zone_norm[1] * h)
        zx2 = int(self._zone_norm[2] * w)
        zy2 = int(self._zone_norm[3] * h)
        rect = (zx1, zy1, zx2, zy2)

        if not self.safe_zone_enabled:
            self._zone_exit_start = None
            self._zone_is_alert = False
            return ZoneStatus(enabled=False, rect=rect, label="SAFE ZONE: OFF")

        if now is None:
            now = time.time()

        any_inside = False
        for p in persons:
            cx, cy = p.center
            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                any_inside = True
                break

        if any_inside:
            self._zone_seen_person = True
            self._zone_exit_start = None
            self._zone_is_alert = False
            return ZoneStatus(
                enabled=True,
                rect=rect,
                person_inside=True,
                exit_duration=0.0,
                is_alert=False,
                label="SAFE ZONE: OK",
            )

        # Trigger exit timer if someone was previously inside, OR someone is currently visible outside
        if self._zone_seen_person or len(persons) > 0:
            if self._zone_exit_start is None:
                self._zone_exit_start = now
            exit_dur = now - self._zone_exit_start
            self._zone_is_alert = exit_dur >= config.ZONE_EXIT_SECONDS
            label = (
                f"ZONE EXIT ALERT! ({int(exit_dur)}s)"
                if self._zone_is_alert
                else f"OUTSIDE ZONE {exit_dur:.1f}s / {config.ZONE_EXIT_SECONDS:.0f}s"
            )
            return ZoneStatus(
                enabled=True,
                rect=rect,
                person_inside=False,
                exit_duration=exit_dur,
                is_alert=self._zone_is_alert,
                label=label,
            )

        return ZoneStatus(enabled=True, rect=rect, person_inside=False, label="SAFE ZONE: WAITING")

    def process_frame(self, frame: np.ndarray) -> List[PersonState]:
        """Run YOLO-Pose on a BGR frame and return updated person states."""
        now = time.time()
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
        if results and results[0].boxes is not None and results[0].keypoints is not None:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
            kps_data = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)

            for box, kp in zip(boxes_xyxy, kps_data):
                x1, y1, x2, y2 = [int(v) for v in box]
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue
                detections.append(((x1, y1, x2, y2), kp))

        active_tracks = self._match_detections(detections, now)

        for track in active_tracks:
            self._analyze_person(track, now)

        return active_tracks

    def _match_detections(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], np.ndarray]],
        now: float,
    ) -> List[PersonState]:
        """Simple, dependency-free nearest-center / IoU matcher."""
        # Prune stale tracks
        stale_ids = [
            tid for tid, t in self._tracks.items() if (now - t.last_seen) > self._track_timeout_sec
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        unmatched_track_ids = set(self._tracks.keys())
        active_tracks: List[PersonState] = []

        for bbox, kp in detections:
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            best_tid: Optional[int] = None
            best_score = float("inf")

            for tid in unmatched_track_ids:
                track = self._tracks[tid]
                dist = math.hypot(cx - track.center[0], cy - track.center[1])
                box_diag = math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
                if dist < max(120.0, box_diag * 0.75) and dist < best_score:
                    best_score = dist
                    best_tid = tid

            if best_tid is not None:
                unmatched_track_ids.remove(best_tid)
                track = self._tracks[best_tid]
                track.bbox = bbox
                track.keypoints = kp
                track.center = (cx, cy)
                track.last_seen = now
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                track = PersonState(
                    track_id=tid,
                    bbox=bbox,
                    keypoints=kp,
                    center=(cx, cy),
                    last_seen=now,
                    anchor_point=(cx, cy),
                    still_since=now,
                )
                self._tracks[tid] = track

            active_tracks.append(track)

        return active_tracks

    def _kp(self, kps: np.ndarray, idx: int) -> Optional[Tuple[float, float]]:
        """Return (x, y) if keypoint confidence passes threshold, else None."""
        x, y, c = kps[idx]
        if c >= self.kp_conf_threshold and (x > 0 or y > 0):
            return (float(x), float(y))
        return None

    def _midpoint(
        self, p1: Optional[Tuple[float, float]], p2: Optional[Tuple[float, float]]
    ) -> Optional[Tuple[float, float]]:
        if p1 is not None and p2 is not None:
            return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
        return p1 or p2

    def _analyze_person(self, person: PersonState, now: float) -> None:
        x1, y1, x2, y2 = person.bbox
        w = max(float(x2 - x1), 1.0)
        h = max(float(y2 - y1), 1.0)
        person.aspect_ratio = w / h

        kps = person.keypoints
        nose = self._kp(kps, NOSE)
        l_eye = self._kp(kps, LEFT_EYE)
        r_eye = self._kp(kps, RIGHT_EYE)
        l_shoulder = self._kp(kps, LEFT_SHOULDER)
        r_shoulder = self._kp(kps, RIGHT_SHOULDER)
        l_wrist = self._kp(kps, LEFT_WRIST)
        r_wrist = self._kp(kps, RIGHT_WRIST)
        l_hip = self._kp(kps, LEFT_HIP)
        r_hip = self._kp(kps, RIGHT_HIP)

        head_pt = nose or self._midpoint(l_eye, r_eye)
        shoulder_mid = self._midpoint(l_shoulder, r_shoulder)
        hip_mid = self._midpoint(l_hip, r_hip)

        # --------------------------------------------------------
        # 1. Fall Posture Evaluation
        # --------------------------------------------------------
        torso_angle: Optional[float] = None
        if shoulder_mid is not None and hip_mid is not None:
            dx = shoulder_mid[0] - hip_mid[0]
            dy = hip_mid[1] - shoulder_mid[1]  # positive when upright (hip below shoulder)
            if dy >= 0:
                torso_angle = math.degrees(math.atan2(abs(dx), max(dy, 1e-6)))
            else:
                # Head/shoulders below hips
                torso_angle = 90.0 + math.degrees(math.atan2(abs(dy), max(abs(dx), 1e-6)))
        person.torso_angle = torso_angle

        is_lying = False
        if torso_angle is not None:
            # Full/upper-to-hip body visible: use torso tilt + aspect ratio
            if torso_angle >= 65.0:
                is_lying = True
            elif torso_angle >= config.FALL_TORSO_ANGLE_DEG and person.aspect_ratio >= 0.85:
                is_lying = True
            elif (
                head_pt is not None
                and hip_mid is not None
                and head_pt[1] >= hip_mid[1] - 0.10 * h
                and person.aspect_ratio >= 0.90
            ):
                is_lying = True
        else:
            # Close-up upper-body fallback (avoid false fall when sitting upright near laptop)
            shoulder_tilted = False
            if l_shoulder is not None and r_shoulder is not None:
                sdx = abs(l_shoulder[0] - r_shoulder[0])
                sdy = abs(l_shoulder[1] - r_shoulder[1])
                shoulder_angle = math.degrees(math.atan2(sdy, max(sdx, 1e-6)))
                shoulder_tilted = shoulder_angle >= 40.0

            head_dropped = (
                head_pt is not None
                and shoulder_mid is not None
                and head_pt[1] >= shoulder_mid[1] - 0.05 * h
            )

            if shoulder_tilted or head_dropped:
                is_lying = True
            elif head_pt is None and shoulder_mid is None and person.aspect_ratio >= config.FALL_ASPECT_RATIO:
                is_lying = True

        if is_lying:
            if person.fall_start_time is None:
                person.fall_start_time = now
            person.fall_duration = now - person.fall_start_time
            if person.fall_duration >= config.FALL_CONFIRM_SECONDS:
                person.is_fall_confirmed = True
        else:
            person.fall_start_time = None
            person.fall_duration = 0.0
            person.is_fall_confirmed = False

        # --------------------------------------------------------
        # 2. SOS Gesture Evaluation (Both hands raised above head)
        # --------------------------------------------------------
        is_sos_pose = False
        if l_wrist is not None and r_wrist is not None:
            if head_pt is not None:
                ref_y = head_pt[1] + 0.05 * h
            elif shoulder_mid is not None:
                ref_y = shoulder_mid[1] - 0.15 * h
            else:
                ref_y = y1 + 0.25 * h

            wrists_above_head = (l_wrist[1] < ref_y) and (r_wrist[1] < ref_y)
            wrists_above_shoulders = True
            if shoulder_mid is not None:
                wrists_above_shoulders = (
                    l_wrist[1] < shoulder_mid[1] - 10.0
                    and r_wrist[1] < shoulder_mid[1] - 10.0
                )

            if wrists_above_head and wrists_above_shoulders and not is_lying:
                is_sos_pose = True

        if is_sos_pose:
            if person.sos_start_time is None:
                person.sos_start_time = now
            person.sos_duration = now - person.sos_start_time
            if person.sos_duration >= config.SOS_CONFIRM_SECONDS:
                person.is_sos_confirmed = True
        else:
            person.sos_start_time = None
            person.sos_duration = 0.0
            person.is_sos_confirmed = False

        # --------------------------------------------------------
        # 3. Inactivity / Stillness Monitoring
        # --------------------------------------------------------
        if self.inactivity_enabled:
            visible_pts = [
                (float(x), float(y))
                for x, y, c in kps
                if c >= self.kp_conf_threshold and (x > 0 or y > 0)
            ]
            if visible_pts:
                motion_pt = (
                    sum(p[0] for p in visible_pts) / len(visible_pts),
                    sum(p[1] for p in visible_pts) / len(visible_pts),
                )
            else:
                motion_pt = person.center

            if person.anchor_point is None:
                person.anchor_point = motion_pt
                person.still_since = now

            move_dist = math.hypot(
                motion_pt[0] - person.anchor_point[0],
                motion_pt[1] - person.anchor_point[1],
            )
            threshold_px = max(config.INACTIVITY_MOVEMENT_PX, 0.04 * h)
            if move_dist > threshold_px:
                person.anchor_point = motion_pt
                person.still_since = now
                person.still_duration = 0.0
                person.is_inactive = False
            else:
                person.still_duration = now - person.still_since
                person.is_inactive = person.still_duration >= config.INACTIVITY_SECONDS
        else:
            person.still_duration = 0.0
            person.is_inactive = False

        # --------------------------------------------------------
        # 4. Priority Status Summary
        # --------------------------------------------------------
        if person.is_fall_confirmed:
            person.posture_label = "FALL DETECTED!"
            person.alert_level = "EMERGENCY"
        elif person.is_sos_confirmed:
            person.posture_label = "SOS EMERGENCY!"
            person.alert_level = "EMERGENCY"
        elif person.fall_start_time is not None:
            person.posture_label = f"FALL CHECK {person.fall_duration:.1f}s"
            person.alert_level = "WARNING"
        elif person.sos_start_time is not None:
            person.posture_label = f"SOS HOLD {person.sos_duration:.1f}s"
            person.alert_level = "WARNING"
        elif person.is_inactive:
            person.posture_label = f"INACTIVE ({int(person.still_duration)}s)"
            person.alert_level = "WARNING"
        else:
            person.posture_label = "NORMAL"
            person.alert_level = "NORMAL"
