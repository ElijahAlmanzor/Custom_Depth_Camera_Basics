"""Step 4: estimate intrinsics for each camera using saved ChArUco detections."""

from pathlib import Path

import cv2
import numpy as np


SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH_M = 0.04
MARKER_LENGTH_M = 0.03
MIN_VALID_CORNERS = 10
MIN_VALID_FRAMES = 10

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CHARUCO_BOARD = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH_M,
    MARKER_LENGTH_M,
    ARUCO_DICT,
)


def calibrate_camera(camera_name, image_dir, charuco_dir, out_dir):
    """Run ChArUco calibration for one camera ('left' or 'right')."""
    print(f"\n=== Calibrating {camera_name} camera ===")

    image_paths = sorted(image_dir.glob("img_*.png"))
    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None
    used_frames = 0

    for image_path in image_paths:
        idx = image_path.stem.split("_")[1]
        metadata_path = charuco_dir / f"data_{idx}.npz"
        if not metadata_path.exists():
            continue

        data = np.load(metadata_path)
        if camera_name == "left":
            corners = data["charucoCornersL"]
            ids = data["charucoIdsL"]
        else:
            corners = data["charucoCornersR"]
            ids = data["charucoIdsR"]

        if corners is None or ids is None:
            continue
        if len(ids) < MIN_VALID_CORNERS:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        if image_size is None:
            image_size = (image.shape[1], image.shape[0])  # (width, height)

        all_charuco_corners.append(corners)
        all_charuco_ids.append(ids)
        used_frames += 1

    if used_frames < MIN_VALID_FRAMES:
        raise RuntimeError(
            f"Not enough valid frames for {camera_name} intrinsics ({used_frames})"
        )

    print(f"Using {used_frames} frames")

    flags = cv2.CALIB_RATIONAL_MODEL
    rms, camera_matrix, distortion, _, _ = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=all_charuco_corners,
        charucoIds=all_charuco_ids,
        board=CHARUCO_BOARD,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None,
        flags=flags,
    )

    print(f"RMS reprojection error: {rms:.4f}")
    print("Camera matrix K:\n", camera_matrix)
    print("Distortion coeffs:\n", distortion.ravel())

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"intrinsics_{camera_name}.npz"
    np.savez(
        out_path,
        K=camera_matrix,
        dist=distortion,
        image_size=image_size,
        rms=rms,
        calib_flags=int(flags),
        squares_x=SQUARES_X,
        squares_y=SQUARES_Y,
        square_length=SQUARE_LENGTH_M,
        marker_length=MARKER_LENGTH_M,
        aruco_dict_id=int(cv2.aruco.DICT_4X4_50),
    )
    print(f"Saved intrinsics to {out_path}")


def main():
    stereo_data_dir = Path("stereo_data")
    charuco_dir = stereo_data_dir / "charuco"
    output_dir = Path("calib_results")

    calibrate_camera("left", stereo_data_dir / "left", charuco_dir, output_dir)
    calibrate_camera("right", stereo_data_dir / "right", charuco_dir, output_dir)


if __name__ == "__main__":
    main()
