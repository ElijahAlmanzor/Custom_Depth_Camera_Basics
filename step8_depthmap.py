"""Step 8: compute and visualize a live depth map from stereo disparity."""

import cv2
import numpy as np


CAMERA_LEFT_INDEX = 1
CAMERA_RIGHT_INDEX = 2
DISPLAY_SCALE = 0.5

# Display range only. Values outside this range are clipped for visualization.
MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 6.0


def main():
    # Load calibration outputs from steps 4 and 5.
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
    Q = stereo["Q"] if "Q" in stereo.files else None

    baseline = float(stereo["baseline"]) if "baseline" in stereo.files else None
    if baseline is None and "t" in stereo.files:
        baseline = float(np.linalg.norm(stereo["t"]))
    if baseline is None or baseline <= 0:
        raise RuntimeError("Stereo baseline is missing/invalid in calib_results/stereo_calib.npz")

    fx = float(P1[0, 0])
    if fx <= 0:
        raise RuntimeError("Invalid P1 matrix (fx <= 0) in calib_results/stereo_calib.npz")

    image_size = tuple(intr_left["image_size"])
    image_size_right = tuple(intr_right["image_size"])
    if image_size_right != image_size:
        raise RuntimeError(
            f"Left/right intrinsics image_size mismatch: left={image_size}, right={image_size_right}"
        )

    if "rms" in intr_left.files and "rms" in intr_right.files:
        print(
            f"Loaded intrinsics RMS: left={float(intr_left['rms']):.4f}, right={float(intr_right['rms']):.4f}"
        )
    if "stereo_rms" in stereo.files:
        print(f"--- TOTAL STEREO RMS ERROR: {float(stereo['stereo_rms']):.4f} ---")

    cap_left = cv2.VideoCapture(CAMERA_LEFT_INDEX, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(CAMERA_RIGHT_INDEX, cv2.CAP_DSHOW)
    if not cap_left.isOpened() or not cap_right.isOpened():
        raise RuntimeError("Could not open both cameras")

    capture_width, capture_height = image_size
    for cap in (cap_left, cap_right):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)

    map_left_1, map_left_2 = cv2.initUndistortRectifyMap(
        K_left, d_left, R1, P1, image_size, cv2.CV_16SC2
    )
    map_right_1, map_right_2 = cv2.initUndistortRectifyMap(
        K_right, d_right, R2, P2, image_size, cv2.CV_16SC2
    )

    # Choose disparity range to cover at least MIN_DEPTH_M.
    # Approximation: disparity_max ~= fx * baseline / min_depth.
    disparity_max = (fx * baseline) / MIN_DEPTH_M
    num_disparities = int(16 * np.ceil(disparity_max / 16.0))
    num_disparities = max(num_disparities, 16 * 4)
    num_disparities = min(num_disparities, 16 * 30)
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

    print("Depth running (press q to quit)")
    print(f"Depth display range: {MIN_DEPTH_M:.2f}m .. {MAX_DEPTH_M:.2f}m")
    print(f"Using baseline={baseline:.4f} m, fx={fx:.2f} px, num_disparities={num_disparities}")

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

    live_size = (first_left.shape[1], first_left.shape[0])
    if live_size != image_size:
        raise RuntimeError(f"Live resolution {live_size} does not match calibration {image_size}")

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
        valid_disparity = disparity > 0.0

        if Q is not None:
            xyz = cv2.reprojectImageTo3D(disparity, Q, handleMissingValues=True)
            depth_m = xyz[:, :, 2].astype(np.float32)
        else:
            # Depth from disparity: Z = f * B / d, in meters when B is in meters.
            depth_m = np.full_like(disparity, np.nan, dtype=np.float32)
            depth_m[valid_disparity] = (fx * baseline) / disparity[valid_disparity]

        # Visualization: nearer pixels appear warmer.
        depth_clipped = np.clip(depth_m, MIN_DEPTH_M, MAX_DEPTH_M)
        depth_vis = (MAX_DEPTH_M - depth_clipped) / (MAX_DEPTH_M - MIN_DEPTH_M)
        depth_vis = (depth_vis * 255.0).astype(np.uint8)
        depth_vis[~valid_disparity] = 0
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)

        left_vis = cv2.cvtColor(gray_left, cv2.COLOR_GRAY2BGR)
        combined = np.hstack([left_vis, depth_color])

        cv2.putText(
            combined,
            "Left (rectified)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            combined,
            "Depth (m)",
            (left_vis.shape[1] + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        combined_display = cv2.resize(
            combined,
            None,
            fx=DISPLAY_SCALE,
            fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_AREA,
        )
        cv2.imshow("Left | Depth map", combined_display)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
