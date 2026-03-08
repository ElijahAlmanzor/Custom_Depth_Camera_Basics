"""Step 6: preview rectified stereo images with horizontal epipolar guides."""

import pickle
from pathlib import Path

import cv2
import numpy as np


CAMERA_LEFT_INDEX = 1
CAMERA_RIGHT_INDEX = 2
LINE_STEP_PX = 40
DISPLAY_SCALE = 0.6


def draw_epipolar_lines(image, step=40, color=(0, 255, 0)):
    """Draw evenly spaced horizontal guide lines (in-place)."""
    height, width = image.shape[:2]
    for y in range(0, height, step):
        cv2.line(image, (0, y), (width, y), color, 1)


def main():
    pkl_path = Path("stereo_calibration.pkl")
    use_prebuilt_maps = False

    # Load calibration either from legacy pickle maps or from step4/step5 .npz files.
    if pkl_path.exists():
        with pkl_path.open("rb") as file:
            calibration = pickle.load(file)
        map_left_1 = calibration["map1_l"]
        map_left_2 = calibration["map2_l"]
        map_right_1 = calibration["map1_r"]
        map_right_2 = calibration["map2_r"]
        map_height, map_width = map_left_1.shape[:2]
        calibration_size = (map_width, map_height)
        use_prebuilt_maps = True
        stereo_rms = None
        print("Loaded rectification maps from stereo_calibration.pkl")
    else:
        try:
            intr_left = np.load("calib_results/intrinsics_left.npz")
            intr_right = np.load("calib_results/intrinsics_right.npz")
            stereo = np.load("calib_results/stereo_calib.npz")
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Missing calibration file(s). Expected either "
                "`stereo_calibration.pkl` or the trio "
                "`calib_results/intrinsics_left.npz`, `calib_results/intrinsics_right.npz`, "
                "and `calib_results/stereo_calib.npz`."
            ) from exc

        K_left = intr_left["K"]
        d_left = intr_left["dist"]
        K_right = intr_right["K"]
        d_right = intr_right["dist"]
        R1 = stereo["R1"]
        R2 = stereo["R2"]
        P1 = stereo["P1"]
        P2 = stereo["P2"]

        calibration_size = tuple(intr_left["image_size"])
        stereo_rms = float(stereo["stereo_rms"]) if "stereo_rms" in stereo else None
        print("Loaded calibration from calib_results/*.npz")

    cap_left = cv2.VideoCapture(CAMERA_LEFT_INDEX, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAMERA_RIGHT_INDEX, cv2.CAP_DSHOW)
    if not cap_left.isOpened() or not cap_right.isOpened():
        raise RuntimeError("Could not open both cameras")

    capture_width, capture_height = calibration_size
    for cap in (cap_left, cap_right):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

    print("Waiting for first frames...")
    first_left = None
    first_right = None
    for _ in range(60):
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if ok_left and ok_right:
            first_left, first_right = frame_left, frame_right
            break
        cv2.waitKey(10)

    if first_left is None or first_right is None:
        raise RuntimeError("Failed to read initial frames from both cameras")

    h_left, w_left = first_left.shape[:2]
    h_right, w_right = first_right.shape[:2]
    print("Live left size :", w_left, h_left)
    print("Live right size:", w_right, h_right)
    print("Calibration size:", calibration_size)
    if stereo_rms is not None:
        print(f"--- TOTAL STEREO RMS ERROR: {stereo_rms:.4f} ---")

    if (w_left, h_left) != calibration_size:
        raise RuntimeError("Live resolution does not match calibration")

    # Build maps only after confirming the live stream matches calibration size.
    if not use_prebuilt_maps:
        map_left_1, map_left_2 = cv2.initUndistortRectifyMap(
            K_left, d_left, R1, P1, (w_left, h_left), cv2.CV_16SC2
        )
        map_right_1, map_right_2 = cv2.initUndistortRectifyMap(
            K_right, d_right, R2, P2, (w_right, h_right), cv2.CV_16SC2
        )
        print("Rectification maps built correctly")

    print("Press q to quit, s to swap cameras")

    while True:
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if not ok_left or not ok_right:
            cv2.waitKey(10)
            continue

        rect_left = cv2.remap(frame_left, map_left_1, map_left_2, cv2.INTER_LINEAR)
        rect_right = cv2.remap(frame_right, map_right_1, map_right_2, cv2.INTER_LINEAR)

        combined = np.hstack([rect_left, rect_right])
        draw_epipolar_lines(combined, step=LINE_STEP_PX)

        cv2.putText(
            combined,
            "Check: do objects sit on the SAME green line? (q=quit, s=swap)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        display = cv2.resize(combined, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow("Rectified stereo diagnostic", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cap_left, cap_right = cap_right, cap_left
            print("Cameras swapped.")

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
