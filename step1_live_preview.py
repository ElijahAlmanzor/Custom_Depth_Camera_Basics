"""Step 1: open two cameras and preview them side by side."""

import time

import cv2
import numpy as np


RES_720 = (1280, 720)
RES_1080 = (1920, 1080)
RES_2K = (2560, 1440)
RES_4K = (3840, 2160)
RES_8K = (7680, 4320)

RESOLUTION_OPTIONS = {
    "A": ("720", RES_720),
    "B": ("1080", RES_1080),
    "C": ("2k", RES_2K),
    "D": ("4k", RES_4K),
    "E": ("8k", RES_8K),
}

PROBE_CAMERA_INDICES = [1, 2]
DISPLAY_HEIGHT = 720


def try_open_camera(index, width=1280, height=720, fps=30):
    """Open a camera index and verify that at least one frame can be read."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow is usually stable on Windows.
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None

    return cap


def resize_to_height(frame, target_height):
    """Keep aspect ratio while resizing to a fixed display height."""
    scale = target_height / frame.shape[0]
    new_width = int(frame.shape[1] * scale)
    return cv2.resize(frame, (new_width, target_height))


def main():
    print("Select capture resolution:")
    for letter, (label, (width, height)) in RESOLUTION_OPTIONS.items():
        print(f"  {letter}) {label} ({width}x{height})")

    selected = input("Choice [A]: ").strip().upper() or "A"
    if selected not in RESOLUTION_OPTIONS:
        print(f"Unknown option '{selected}', defaulting to A.")
        selected = "A"

    _, (capture_width, capture_height) = RESOLUTION_OPTIONS[selected]

    opened_caps = {}
    for camera_index in PROBE_CAMERA_INDICES:
        cap = try_open_camera(camera_index, width=capture_width, height=capture_height)
        if cap is not None:
            opened_caps[camera_index] = cap
            print(f"Opened camera index {camera_index}")

    if len(opened_caps) < 2:
        print("Could not open at least two cameras.")
        print("Try different USB ports, unplug/replug cameras, or close apps using cameras.")
        for cap in opened_caps.values():
            cap.release()
        return

    # Use the first two successfully opened indices as (left, right).
    left_index, right_index = sorted(opened_caps.keys())[:2]
    cap_left = opened_caps[left_index]
    cap_right = opened_caps[right_index]
    print(f"Using indices: left={left_index}, right={right_index}")

    # Release any additional camera handles we no longer need.
    for camera_index, cap in opened_caps.items():
        if camera_index not in (left_index, right_index):
            cap.release()

    last_timestamp = time.time()

    while True:
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()

        if not ok_left or frame_left is None:
            frame_left = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame_left,
                "Left camera read failed",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

        if not ok_right or frame_right is None:
            frame_right = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame_right,
                "Right camera read failed",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

        frame_left = resize_to_height(frame_left, DISPLAY_HEIGHT)
        frame_right = resize_to_height(frame_right, DISPLAY_HEIGHT)

        # Simple instant FPS estimate from the time between frames.
        now = time.time()
        fps = 1.0 / max(1e-6, (now - last_timestamp))
        last_timestamp = now

        cv2.putText(
            frame_left,
            f"L idx {left_index}  FPS {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame_right,
            f"R idx {right_index}  FPS {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

        stereo_preview = np.hstack([frame_left, frame_right])
        cv2.imshow("Stereo preview (press q to quit)", stereo_preview)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
