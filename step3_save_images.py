"""Step 3: capture stereo image pairs and matching ChArUco corner metadata."""

from pathlib import Path

import cv2
import numpy as np


CAMERA_LEFT_INDEX = 0
CAMERA_RIGHT_INDEX = 1
CAPTURE_SIZE = (1280, 720)

SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH_M = 0.04
MARKER_LENGTH_M = 0.03

MIN_CHARUCO_CORNERS = 15
DISPLAY_SCALE = 0.6  # UI-only; does not affect saved files.


def detect_charuco(frame, detector, board):
    """
    Detect ChArUco on one frame and draw overlays in-place.
    Returns (is_valid, charuco_corners, charuco_ids).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    charuco_corners = None
    charuco_ids = None
    is_valid = False

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        if retval > MIN_CHARUCO_CORNERS:
            is_valid = True
            cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids)

    return is_valid, charuco_corners, charuco_ids


def main():
    cap_left = cv2.VideoCapture(CAMERA_LEFT_INDEX, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAMERA_RIGHT_INDEX, cv2.CAP_DSHOW)
    if not cap_left.isOpened() or not cap_right.isOpened():
        raise RuntimeError("Could not open both cameras")

    capture_width, capture_height = CAPTURE_SIZE
    for cap in (cap_left, cap_right):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH_M,
        MARKER_LENGTH_M,
        aruco_dict,
    )
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    base_dir = Path("stereo_data")
    left_dir = base_dir / "left"
    right_dir = base_dir / "right"
    charuco_dir = base_dir / "charuco"
    for directory in (left_dir, right_dir, charuco_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Continue numbering from existing captures, if any.
    image_index = len(list(left_dir.glob("*.png")))

    print("Stereo ChArUco data capture")
    print("Press SPACE to save a stereo pair")
    print("Press q to quit")

    while True:
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if not ok_left or not ok_right:
            break

        valid_left, corners_left, ids_left = detect_charuco(frame_left, detector, board)
        valid_right, corners_right, ids_right = detect_charuco(frame_right, detector, board)

        both_valid = valid_left and valid_right
        status = "VALID" if both_valid else "INVALID"
        status_color = (0, 255, 0) if both_valid else (0, 0, 255)

        cv2.putText(
            frame_left, f"L {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2
        )
        cv2.putText(
            frame_right, f"R {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2
        )

        stereo_full = np.hstack([frame_left, frame_right])
        stereo_display = cv2.resize(
            stereo_full,
            None,
            fx=DISPLAY_SCALE,
            fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_AREA,
        )
        cv2.imshow("Stereo Capture", stereo_display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if both_valid:
                left_path = left_dir / f"img_{image_index:03d}.png"
                right_path = right_dir / f"img_{image_index:03d}.png"
                meta_path = charuco_dir / f"data_{image_index:03d}.npz"

                cv2.imwrite(str(left_path), frame_left)
                cv2.imwrite(str(right_path), frame_right)
                np.savez(
                    meta_path,
                    charucoCornersL=corners_left,
                    charucoIdsL=ids_left,
                    charucoCornersR=corners_right,
                    charucoIdsR=ids_right,
                )

                print(f"Saved stereo pair {image_index:03d}")
                image_index += 1
            else:
                print("Rejected frame, ChArUco not valid in both cameras")
        elif key == ord("q"):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
