"""Step 5: estimate stereo extrinsics and compute rectification transforms."""

from pathlib import Path

import cv2
import numpy as np


SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH_M = 0.04
MARKER_LENGTH_M = 0.03
MIN_COMMON_CORNERS = 10
MIN_VALID_STEREO_FRAMES = 10

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CHARUCO_BOARD = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    SQUARE_LENGTH_M,
    MARKER_LENGTH_M,
    ARUCO_DICT,
)


def main():
    stereo_data_dir = Path("stereo_data")
    charuco_dir = stereo_data_dir / "charuco"

    # 1) Load intrinsics from step 4.
    intrinsics_left = np.load("calib_results/intrinsics_left.npz")
    intrinsics_right = np.load("calib_results/intrinsics_right.npz")

    K_left = intrinsics_left["K"]
    d_left = intrinsics_left["dist"]
    K_right = intrinsics_right["K"]
    d_right = intrinsics_right["dist"]

    image_size = tuple(intrinsics_left["image_size"])
    image_size_right = tuple(intrinsics_right["image_size"])
    if image_size_right != image_size:
        raise RuntimeError(
            f"Left/right intrinsics image_size mismatch: left={image_size}, right={image_size_right}"
        )

    if "rms" in intrinsics_left.files and "rms" in intrinsics_right.files:
        print(
            "Loaded intrinsics RMS: "
            f"left={float(intrinsics_left['rms']):.4f}, "
            f"right={float(intrinsics_right['rms']):.4f}"
        )

    # 2) Sanity-check that this script uses the same board definition as step 4.
    if "squares_x" in intrinsics_left.files:
        board_from_step4 = (
            int(intrinsics_left["squares_x"]),
            int(intrinsics_left["squares_y"]),
            float(intrinsics_left["square_length"]),
            float(intrinsics_left["marker_length"]),
        )
        board_here = (SQUARES_X, SQUARES_Y, SQUARE_LENGTH_M, MARKER_LENGTH_M)
        if board_from_step4 != board_here:
            raise RuntimeError(
                "Board definition mismatch vs saved intrinsics: "
                f"step4={board_from_step4}, step5={board_here}"
            )

    # 3) Build stereo correspondences from the saved metadata.
    left_image_paths = sorted((stereo_data_dir / "left").glob("img_*.png"))
    if not left_image_paths:
        raise RuntimeError(f"No images found under {stereo_data_dir / 'left'}")

    sample = cv2.imread(str(left_image_paths[0]))
    if sample is None:
        raise RuntimeError(f"Failed to read sample image: {left_image_paths[0]}")
    sample_size = (sample.shape[1], sample.shape[0])
    if sample_size != image_size:
        raise RuntimeError(
            f"Saved images size {sample_size} does not match intrinsics image_size {image_size}"
        )

    object_points = []
    image_points_left = []
    image_points_right = []
    used_frames = 0

    chessboard_corners_3d = CHARUCO_BOARD.getChessboardCorners()  # shape: (N, 3)

    for image_path in left_image_paths:
        idx = image_path.stem.split("_")[1]
        metadata_path = charuco_dir / f"data_{idx}.npz"
        if not metadata_path.exists():
            continue

        data = np.load(metadata_path)
        corners_left = data["charucoCornersL"]
        ids_left = data["charucoIdsL"]
        corners_right = data["charucoCornersR"]
        ids_right = data["charucoIdsR"]

        if corners_left is None or ids_left is None or corners_right is None or ids_right is None:
            continue

        ids_left_flat = ids_left.flatten()
        ids_right_flat = ids_right.flatten()
        common_ids = np.intersect1d(ids_left_flat, ids_right_flat)
        if len(common_ids) < MIN_COMMON_CORNERS:
            continue

        objp = []
        imgp_left = []
        imgp_right = []

        for corner_id in common_ids:
            left_index = np.where(ids_left_flat == corner_id)[0][0]
            right_index = np.where(ids_right_flat == corner_id)[0][0]

            objp.append(chessboard_corners_3d[corner_id])
            imgp_left.append(corners_left[left_index][0])
            imgp_right.append(corners_right[right_index][0])

        object_points.append(np.asarray(objp, dtype=np.float32))
        image_points_left.append(np.asarray(imgp_left, dtype=np.float32))
        image_points_right.append(np.asarray(imgp_right, dtype=np.float32))
        used_frames += 1

    if used_frames < MIN_VALID_STEREO_FRAMES:
        raise RuntimeError(f"Not enough valid stereo frames ({used_frames})")

    print(f"Using {used_frames} stereo frames")

    # 4) Stereo calibration.
    # Keep intrinsics fixed and preserve the same distortion model used in step 4.
    flags = cv2.CALIB_FIX_INTRINSIC

    saved_flags_left = int(intrinsics_left["calib_flags"]) if "calib_flags" in intrinsics_left.files else None
    saved_flags_right = int(intrinsics_right["calib_flags"]) if "calib_flags" in intrinsics_right.files else None
    if saved_flags_left is not None and saved_flags_right is not None and saved_flags_left != saved_flags_right:
        raise RuntimeError(
            f"Left/right intrinsics flags mismatch: left={saved_flags_left}, right={saved_flags_right}"
        )

    if saved_flags_left is not None:
        flags |= (saved_flags_left & cv2.CALIB_RATIONAL_MODEL)
    elif d_left.size > 5 or d_right.size > 5:
        flags |= cv2.CALIB_RATIONAL_MODEL

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    stereo_rms, _, _, _, _, R, t, _, _ = cv2.stereoCalibrate(
        object_points,
        image_points_left,
        image_points_right,
        K_left,
        d_left,
        K_right,
        d_right,
        image_size,
        criteria=criteria,
        flags=flags,
    )

    print(f"--- TOTAL STEREO RMS ERROR: {stereo_rms:.4f} ---")
    print("Rotation R:\n", R)
    print("Translation t (m):\n", t.T)

    baseline = np.linalg.norm(t)
    print(f"Baseline (m): {baseline:.4f}")

    # 5) Rectification.
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K_left,
        d_left,
        K_right,
        d_right,
        image_size,
        R,
        t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    # 6) Save outputs for steps 6-8.
    output_dir = Path("calib_results")
    output_dir.mkdir(exist_ok=True)
    np.savez(
        output_dir / "stereo_calib.npz",
        stereo_rms=stereo_rms,
        R=R,
        t=t,
        baseline=baseline,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        roi1=roi1,
        roi2=roi2,
    )
    print("Saved stereo calibration to calib_results/stereo_calib.npz")


if __name__ == "__main__":
    main()
