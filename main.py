"""Main entry point for Elderly Assistance System (PC Webcam + YOLO-Pose + OpenCV)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Union

import cv2

import config
from src.alerter import AlertManager
from src.detector import ElderlyDetector
from src.ui import draw_hud


def parse_source(raw: str) -> Union[int, str]:
    """Convert numeric camera index string to int, otherwise keep as path/URL."""
    try:
        return int(raw)
    except ValueError:
        return raw


def open_camera(source: Union[int, str]) -> cv2.VideoCapture:
    """Open PC webcam (preferring DirectShow on Windows for fast startup) or video/URL."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            return cap
        cap.release()

    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Elderly Assistance System using PC Webcam, OpenCV, and YOLO-Pose."
    )
    parser.add_argument(
        "--source",
        default=str(config.CAMERA_SOURCE),
        help="Camera index (0, 1, ...), video file path, or stream URL (default: 0)",
    )
    parser.add_argument(
        "--model",
        default=config.MODEL_NAME,
        help=f"YOLO-Pose model file (default: {config.MODEL_NAME})",
    )
    parser.add_argument("--no-sound", action="store_true", help="Disable voice/beep alarm sound")
    parser.add_argument("--no-inactivity", action="store_true", help="Disable inactivity warning")
    parser.add_argument("--no-zone", action="store_true", help="Disable Safe Zone exit monitoring")
    parser.add_argument("--debug", action="store_true", help="Show debug metrics (aspect ratio, torso angle)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = parse_source(args.source)

    print("============================================================")
    print("  Elderly Assistance System (YOLO-Pose + OpenCV)")
    print("============================================================")
    print(f"[INFO] Loading model: {args.model} ...")
    detector = ElderlyDetector(
        model_name=args.model,
        inactivity_enabled=not args.no_inactivity and config.INACTIVITY_ENABLED,
        safe_zone_enabled=not args.no_zone and config.SAFE_ZONE_ENABLED,
    )
    alerter = AlertManager(sound_enabled=not args.no_sound and config.SOUND_ENABLED)
    print(f"[INFO] Compute device: {detector.device_label}")
    print(f"[INFO] Opening camera source: {source} ...")

    cap = open_camera(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {source}")
        print("[TIP] Make sure no other app is using the webcam, or try --source 1")
        sys.exit(1)

    print("[INFO] System running! Press 'Q' or 'ESC' in the video window to quit.")

    debug_mode = args.debug
    prev_time = time.time()
    fps = 0.0
    toast_text: Optional[str] = None
    toast_until = 0.0

    # Mouse drag state for live Safe Zone redrawing
    drag_state = {"active": False, "start": (0, 0), "end": (0, 0), "frame_shape": (720, 1280)}

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal toast_text, toast_until
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_state["active"] = True
            drag_state["start"] = (x, y)
            drag_state["end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag_state["active"]:
            drag_state["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag_state["active"]:
            drag_state["active"] = False
            drag_state["end"] = (x, y)
            fh, fw = drag_state["frame_shape"][:2]
            sx, sy = drag_state["start"]
            if abs(x - sx) >= 40 and abs(y - sy) >= 40:
                detector.safe_zone_enabled = True
                detector.set_safe_zone_pixels(sx, sy, x, y, fw, fh)
                toast_text = "Safe Zone Updated!"
                toast_until = time.time() + 2.0

    cv2.namedWindow(config.WINDOW_TITLE)
    cv2.setMouseCallback(config.WINDOW_TITLE, on_mouse)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame (camera disconnected or video ended).")
                break

            # Mirror webcam for natural self-view during live demo
            if isinstance(source, int):
                frame = cv2.flip(frame, 1)

            drag_state["frame_shape"] = frame.shape
            persons = detector.process_frame(frame)
            now = time.time()
            zone_status = detector.evaluate_safe_zone(persons, frame.shape, now)

            # Calculate smoothed FPS
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            active_toast = toast_text if now < toast_until else None
            drag_rect = (
                (drag_state["start"][0], drag_state["start"][1], drag_state["end"][0], drag_state["end"][1])
                if drag_state["active"]
                else None
            )
            annotated = draw_hud(
                frame=frame,
                persons=persons,
                fps=fps,
                device_label=detector.device_label,
                sound_enabled=alerter.sound_enabled,
                inactivity_enabled=detector.inactivity_enabled,
                debug=debug_mode,
                toast_text=active_toast,
                zone_status=zone_status,
                drag_rect=drag_rect,
                is_recording_clip=alerter.is_recording_clip,
            )

            # Feed frame into rolling event video clip buffer
            finished_clip = alerter.push_frame(annotated)
            if finished_clip:
                toast_text = "Event Video Clip Saved & Sent!"
                toast_until = now + 2.5

            # Trigger alerts using the annotated frame (so snapshots & clips include HUD)
            for p in persons:
                if p.is_fall_confirmed:
                    saved = alerter.trigger_alert(
                        event_type="FALL",
                        person_id=p.track_id,
                        details=f"Fallen posture for {p.fall_duration:.1f}s",
                        frame=annotated,
                        is_emergency=True,
                    )
                    if saved:
                        toast_text = "FALL Alert + Clip Recording!"
                        toast_until = now + 2.5
                elif p.is_sos_confirmed:
                    saved = alerter.trigger_alert(
                        event_type="SOS",
                        person_id=p.track_id,
                        details=f"Both hands raised for {p.sos_duration:.1f}s",
                        frame=annotated,
                        is_emergency=True,
                    )
                    if saved:
                        toast_text = "SOS Alert + Clip Recording!"
                        toast_until = now + 2.5
                elif p.is_inactive:
                    saved = alerter.trigger_alert(
                        event_type="INACTIVITY",
                        person_id=p.track_id,
                        details=f"No movement for {int(p.still_duration)}s",
                        frame=annotated,
                        is_emergency=False,
                    )
                    if saved:
                        toast_text = "Inactivity Alert Logged!"
                        toast_until = now + 2.5

            if zone_status.is_alert:
                saved = alerter.trigger_alert(
                    event_type="ZONE_EXIT",
                    person_id=0,
                    details=f"Left Safe Zone for {int(zone_status.exit_duration)}s",
                    frame=annotated,
                    is_emergency=True,
                )
                if saved:
                    toast_text = "ZONE EXIT Alert + Clip Recording!"
                    toast_until = now + 2.5

            cv2.imshow(config.WINDOW_TITLE, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key in (ord("r"), ord("R")):
                detector.reset_alerts()
                toast_text = "Alerts Reset"
                toast_until = now + 2.0
            elif key in (ord("m"), ord("M")):
                alerter.sound_enabled = not alerter.sound_enabled
                toast_text = f"Sound: {'ON' if alerter.sound_enabled else 'OFF'}"
                toast_until = now + 2.0
            elif key in (ord("z"), ord("Z")):
                detector.safe_zone_enabled = not detector.safe_zone_enabled
                toast_text = f"Safe Zone: {'ON' if detector.safe_zone_enabled else 'OFF'}"
                toast_until = now + 2.0
            elif key in (ord("i"), ord("I")):
                detector.inactivity_enabled = not detector.inactivity_enabled
                toast_text = f"Inactivity Monitor: {'ON' if detector.inactivity_enabled else 'OFF'}"
                toast_until = now + 2.0
            elif key in (ord("d"), ord("D")):
                debug_mode = not debug_mode
                toast_text = f"Debug Overlay: {'ON' if debug_mode else 'OFF'}"
                toast_until = now + 2.0
            elif key in (ord("s"), ord("S")):
                path = alerter.save_snapshot(annotated, prefix="manual")
                print(f"[INFO] Manual snapshot saved: {path}")
                toast_text = "Snapshot Saved!"
                toast_until = now + 2.0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] System stopped.")


if __name__ == "__main__":
    main()
