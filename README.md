# Stereo Vision Pipeline (8 Steps)

This repo contains a full stereo pipeline using two webcams and a printed ChArUco board.
Run the scripts in order from `step1` to `step8`.

## Step 1: Live Preview (`step1_live_preview.py`)
Open both cameras side by side to confirm camera indices, resolution, and stable streaming.

## Step 2: ChArUco Overlay (`step2_overlay_charuco.py`)
Detect ArUco markers and ChArUco corners in both live feeds, then draw overlays to verify detection quality.

## Step 3: Save Stereo Data (`step3_save_images.py`)
Capture synchronized left/right image pairs and save corresponding ChArUco corner metadata when both views are valid.

## Step 4: Per-Camera Intrinsics (`step4_get_intrinsics.py`)
Estimate each camera's intrinsics and distortion coefficients from saved ChArUco detections.

## Step 5: Stereo Calibration + Rectification (`step5_stereo_calibration.py`)
Estimate camera-to-camera rotation/translation, baseline, and rectification outputs (`R1`, `R2`, `P1`, `P2`, `Q`).

## Step 6: Rectified Diagnostic View (`step6_rectification_epipolar_lines.py`)
Show rectified stereo video with horizontal guide lines to confirm correspondence alignment.

## Step 7: Live Disparity (`step7_disparity.py`)
Run StereoSGBM on rectified frames and display a disparity visualization.

## Step 8: Live Depth Map (`step8_depthmap.py`)
Convert disparity into metric depth (meters) and display a colorized depth map.

## Notes
- Camera indices differ across some scripts. Adjust `CAMERA_LEFT_INDEX` and `CAMERA_RIGHT_INDEX` per script if needed.
- Capture resolution must match calibration resolution.
- For extra detail, see `stereo_vision_pipeline.tex`.
