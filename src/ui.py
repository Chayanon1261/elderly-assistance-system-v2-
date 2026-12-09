"""OpenCV HUD and skeleton rendering for Elderly Assistance System."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from src.detector import PersonState, ZoneStatus

# COCO skeleton bone pairs
SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

COLOR_GREEN = (60, 210, 90)
COLOR_ORANGE = (0, 175, 255)
COLOR_RED = (40, 40, 245)
COLOR_WHITE = (245, 245, 245)
COLOR_DARK = (25, 25, 30)
COLOR_CYAN = (230, 210, 40)


def _alert_color(alert_level: str) -> Tuple[int, int, int]:
    if alert_level == "EMERGENCY":
        return COLOR_RED
    if alert_level == "WARNING":
        return COLOR_ORANGE
    return COLOR_GREEN


def draw_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    kp_conf: float = config.KEYPOINT_CONF_THRESHOLD,
    bone_color: Tuple[int, int, int] = COLOR_CYAN,
) -> None:
    """Draw pose keypoints and connecting limbs on the frame."""
    for i, j in SKELETON_EDGES:
        x1, y1, c1 = keypoints[i]
        x2, y2, c2 = keypoints[j]
        if c1 >= kp_conf and c2 >= kp_conf and (x1 > 0 or y1 > 0) and (x2 > 0 or y2 > 0):
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), bone_color, 2, cv2.LINE_AA)

    for idx in range(len(keypoints)):
        x, y, c = keypoints[idx]
        if c >= kp_conf and (x > 0 or y > 0):
            cv2.circle(frame, (int(x), int(y)), 4, COLOR_WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(x), int(y)), 4, bone_color, 1, cv2.LINE_AA)


def draw_person(frame: np.ndarray, person: PersonState, debug: bool = False) -> None:
    """Draw bounding box, skeleton, status badge, and progress timer for one person."""
    color = _alert_color(person.alert_level)
    draw_skeleton(frame, person.keypoints, bone_color=color)

    x1, y1, x2, y2 = person.bbox
    thickness = 3 if person.alert_level == "EMERGENCY" else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label badge above bounding box
    label = f"ID #{person.track_id} | {person.posture_label}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    badge_y1 = max(58, y1 - th - 14)
    badge_y2 = badge_y1 + th + 10
    cv2.rectangle(frame, (x1, badge_y1), (x1 + tw + 14, badge_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 7, badge_y2 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Progress bar during Fall or SOS countdown
    progress = 0.0
    if person.fall_start_time is not None and not person.is_fall_confirmed:
        progress = min(1.0, person.fall_duration / max(config.FALL_CONFIRM_SECONDS, 0.1))
    elif person.sos_start_time is not None and not person.is_sos_confirmed:
        progress = min(1.0, person.sos_duration / max(config.SOS_CONFIRM_SECONDS, 0.1))

    if progress > 0.0:
        bar_w = max(80, x2 - x1)
        bar_y = badge_y2 + 4
        cv2.rectangle(frame, (x1, bar_y), (x1 + bar_w, bar_y + 8), COLOR_DARK, -1)
        cv2.rectangle(frame, (x1, bar_y), (x1 + int(bar_w * progress), bar_y + 8), COLOR_ORANGE, -1)

    if debug:
        angle_str = f"{person.torso_angle:.0f}deg" if person.torso_angle is not None else "N/A"
        info = f"AR:{person.aspect_ratio:.2f} Angle:{angle_str} Still:{person.still_duration:.1f}s"
        cv2.putText(
            frame,
            info,
            (x1, min(frame.shape[0] - 42, y2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )


def draw_safe_zone(
    frame: np.ndarray,
    zone_status: Optional[ZoneStatus],
    drag_rect: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Draw the Safe Zone rectangle and status tag (plus live mouse drag preview)."""
    if drag_rect is not None:
        dx1, dy1, dx2, dy2 = drag_rect
        cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), COLOR_CYAN, 2)
        cv2.putText(
            frame,
            "Drawing new Safe Zone...",
            (min(dx1, dx2) + 6, max(70, min(dy1, dy2) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLOR_CYAN,
            2,
            cv2.LINE_AA,
        )
        return

    if zone_status is None or not zone_status.enabled:
        return

    zx1, zy1, zx2, zy2 = zone_status.rect
    if zone_status.is_alert:
        z_color = COLOR_RED
    elif zone_status.exit_duration > 0.0:
        z_color = COLOR_ORANGE
    elif zone_status.person_inside:
        z_color = COLOR_GREEN
    else:
        z_color = COLOR_CYAN

    # Subtle tinted fill on zone
    overlay = frame.copy()
    cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), z_color, -1)
    cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

    # Border & corner accents
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), z_color, 2)

    # Zone status tag in top-left corner of zone
    (tw, th), _ = cv2.getTextSize(zone_status.label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    tag_y1 = max(58, zy1)
    cv2.rectangle(frame, (zx1, tag_y1), (zx1 + tw + 14, tag_y1 + th + 12), z_color, -1)
    cv2.putText(
        frame,
        zone_status.label,
        (zx1 + 7, tag_y1 + th + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )


def draw_hud(
    frame: np.ndarray,
    persons: List[PersonState],
    fps: float,
    device_label: str,
    sound_enabled: bool,
    inactivity_enabled: bool,
    debug: bool,
    toast_text: Optional[str] = None,
    zone_status: Optional[ZoneStatus] = None,
    drag_rect: Optional[Tuple[int, int, int, int]] = None,
    is_recording_clip: bool = False,
) -> np.ndarray:
    """Render full HUD overlay on the frame."""
    h, w = frame.shape[:2]

    # Draw Safe Zone behind person skeletons
    draw_safe_zone(frame, zone_status, drag_rect=drag_rect)

    # Determine overall system state
    emergency_reason = None
    warning_reason = None
    for p in persons:
        if p.is_fall_confirmed:
            emergency_reason = f"EMERGENCY: FALL DETECTED (Person #{p.track_id})"
            break
        if p.is_sos_confirmed:
            emergency_reason = f"EMERGENCY: SOS GESTURE (Person #{p.track_id})"
            break
        if p.alert_level == "WARNING" and warning_reason is None:
            warning_reason = f"WARNING: {p.posture_label} (Person #{p.track_id})"

    if emergency_reason is None and zone_status is not None and zone_status.is_alert:
        emergency_reason = "ALERT: PERSON LEFT SAFE ZONE"
    elif warning_reason is None and zone_status is not None and zone_status.exit_duration > 0:
        warning_reason = zone_status.label

    # Draw all detected persons
    for person in persons:
        draw_person(frame, person, debug=debug)

    # Top semi-transparent bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), COLOR_DARK, -1)
    cv2.rectangle(overlay, (0, h - 34), (w, h), COLOR_DARK, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # System title & status badge
    cv2.putText(
        frame,
        "ELDERLY ASSISTANCE SYSTEM",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    if emergency_reason:
        # Flashing red alert banner
        flash_on = int(time.time() * 4) % 2 == 0
        banner_color = COLOR_RED if flash_on else (15, 15, 140)
        cv2.rectangle(frame, (0, 54), (w, 98), banner_color, -1)
        cv2.putText(
            frame,
            f"!!! {emergency_reason} - Press [R] to Reset !!!",
            (20, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
        # Red border around screen
        if flash_on:
            cv2.rectangle(frame, (2, 2), (w - 3, h - 3), COLOR_RED, 6)
        status_text, status_color = "EMERGENCY", COLOR_RED
    elif warning_reason:
        status_text, status_color = "WARNING", COLOR_ORANGE
    else:
        status_text, status_color = "NORMAL", COLOR_GREEN

    # Status pill
    cv2.rectangle(frame, (375, 12), (505, 42), status_color, -1)
    cv2.putText(
        frame,
        status_text,
        (389, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Recording clip indicator
    if is_recording_clip:
        rec_x = w - 135
        rec_y = 66 if not emergency_reason else 110
        cv2.rectangle(frame, (rec_x, rec_y), (w - 16, rec_y + 28), COLOR_RED, -1)
        cv2.circle(frame, (rec_x + 14, rec_y + 14), 5, COLOR_WHITE, -1)
        cv2.putText(
            frame,
            "REC CLIP",
            (rec_x + 26, rec_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )

    # Right side metrics
    sound_str = "ON" if sound_enabled else "OFF"
    zone_str = "ON" if (zone_status and zone_status.enabled) else "OFF"
    metrics = f"FPS:{fps:4.1f} | People:{len(persons)} | Zone:{zone_str} | Sound:{sound_str} | {device_label}"
    (mw, _), _ = cv2.getTextSize(metrics, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(
        frame,
        metrics,
        (max(520, w - mw - 16), 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )

    # Bottom keyboard shortcuts bar
    controls = "[Q] Quit  [R] Reset  [M] Sound  [Z] Safe Zone  [I] Inactivity  [S] Snapshot  [D] Debug  |  Drag Mouse: Redraw Zone"
    cv2.putText(
        frame,
        controls,
        (16, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 210, 215),
        1,
        cv2.LINE_AA,
    )

    # Optional toast message
    if toast_text:
        (tw, th), _ = cv2.getTextSize(toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        tx = w - tw - 28
        ty = h - 52
        cv2.rectangle(frame, (tx - 10, ty - th - 10), (tx + tw + 10, ty + 8), COLOR_DARK, -1)
        cv2.rectangle(frame, (tx - 10, ty - th - 10), (tx + tw + 10, ty + 8), COLOR_CYAN, 1)
        cv2.putText(frame, toast_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLOR_WHITE, 2, cv2.LINE_AA)

    return frame
