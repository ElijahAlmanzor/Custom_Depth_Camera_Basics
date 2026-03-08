"""Step 7: compute and visualize a live disparity map from rectified stereo feeds."""

import cv2
import numpy as np


CAMERA_LEFT_INDEX = 1
CAMERA_RIGHT_INDEX = 2
CAPTURE_SIZE = (1280, 720)
DISPLAY_SCALE = 0.6


def main():
    cap_left = cv2.VideoCapture(CAMERA_LEFT_INDEX, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAMERA_RIGHT_INDEX, cv2.CAP_DSHOW)
    if not cap_left.isOpened() or not cap_right.isOpened():
        raise RuntimeError("Could not open both cameras")

    capture_width, capture_height = CAPTURE_SIZE
    for cap in (cap_left, cap_right):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

    # Load calibration products from steps 4 and 5.
    intr_left = np.load("calib_results/intrinsics_left.npz")
    intr_right = np.load("calib_results/intrinsics_right.npz")
    stereo = np.load("calib_results/stereo_calib.npz")

    K_left = intr_left["K"]
    d_left = intr_left["dist"]
    K_right = intr_right["K"]
    d_right = intr_right["dist"]
    R1 = stereo["R1"]
    R2 = stereo["R2"]
    P1 = stereo["P1"]
    P2 = stereo["P2"]

    image_size = tuple(intr_left["image_size"])
    image_size_right = tuple(intr_right["image_size"])
    if image_size_right != image_size:
        raise RuntimeError(
            f"Left/right intrinsics image_size mismatch: left={image_size}, right={image_size_right}"
        )
    if image_size != CAPTURE_SIZE:
        raise RuntimeError(
            f"Calibration is {image_size}, but this pipeline is set to 720p {CAPTURE_SIZE}. "
            "Re-run step3 (capture) + step4/step5 (calibration) at 720p."
        )

    map_left_1, map_left_2 = cv2.initUndistortRectifyMap(
        K_left, d_left, R1, P1, image_size, cv2.CV_16SC2
    )
    map_right_1, map_right_2 = cv2.initUndistortRectifyMap(
        K_right, d_right, R2, P2, image_size, cv2.CV_16SC2
    )

    # StereoSGBM settings.
    num_disparities = 16 * 8  # Must be a multiple of 16.
    block_size = 5  # Must be odd; typical range is 3-11.
    stereo_sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size**2,
        P2=32 * 3 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    print("Disparity running (press q to quit)")

    while True:
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if not ok_left or not ok_right:
            break

        rect_left = cv2.remap(frame_left, map_left_1, map_left_2, cv2.INTER_LINEAR)
        rect_right = cv2.remap(frame_right, map_right_1, map_right_2, cv2.INTER_LINEAR)

        gray_left = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
        disparity = stereo_sgbm.compute(gray_left, gray_right).astype(np.float32) / 16.0

        # Normalize disparity only for display.
        disparity_vis = cv2.normalize(
            disparity,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
        ).astype(np.uint8)

        combined = np.hstack(
            [
                cv2.cvtColor(gray_left, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(disparity_vis, cv2.COLOR_GRAY2BGR),
            ]
        )
        combined_display = cv2.resize(
            combined,
            None,
            fx=DISPLAY_SCALE,
            fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_AREA,
        )
        cv2.imshow("Left (rectified) | Disparity", combined_display)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
