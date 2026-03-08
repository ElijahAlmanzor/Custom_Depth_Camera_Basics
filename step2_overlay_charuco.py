"""Step 2: show live ChArUco detections on both camera feeds."""

import cv2
import numpy as np


CAMERA_LEFT_INDEX = 1
CAMERA_RIGHT_INDEX = 2
CAPTURE_SIZE = (1280, 720)
DISPLAY_HEIGHT = 720

# Keep these values aligned with the printed board and later calibration steps.
SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH_M = 0.04
MARKER_LENGTH_M = 0.03


def resize_to_height(frame, target_height):
    scale = target_height / frame.shape[0]
    return cv2.resize(frame, (int(frame.shape[1] * scale), target_height))


def detect_and_draw_charuco(frame, detector, board):
    """Detect markers/corners and draw overlays in-place on a frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return

    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        corners, ids, gray, board
    )
    if retval > 0:
        cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids)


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

    print("ChArUco overlay running. Press q to quit.")

    while True:
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if not ok_left or not ok_right:
            break

        detect_and_draw_charuco(frame_left, detector, board)
        detect_and_draw_charuco(frame_right, detector, board)

        frame_left = resize_to_height(frame_left, DISPLAY_HEIGHT)
        frame_right = resize_to_height(frame_right, DISPLAY_HEIGHT)
        stereo_display = np.hstack([frame_left, frame_right])

        cv2.imshow("Stereo ChArUco Overlay", stereo_display)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
