"""
main.py — orchestration. Edit the CONFIG block, then `python main.py`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from Dectection import (
    L515,
    run_full_pipeline,
)
from file_correction import correct_fold
from cap_l515 import capture
from Convertion_cord import pixel_to_robot
from Dobot_test import Robot, Gripper, get_part


# ------------------------------------------------------------
# CONFIG (edit for your machine)
# ------------------------------------------------------------
base = Path("/Users/ITSum/Desktop/RealSenseD405/BinPickingProject/vision_Notebook/l515_callibration_25")

model_dir    = base.parent / "runs/detect"
yolo_weights = model_dir / "train2/weights/best.pt"
sam_weights  = model_dir / "SAM/sam2.1_b.pt"
rgb_path     = base / "rgb_0000.png"
Depth_path   = base / "depth_0000.npy"
data_path    = base

TOP_K = 1
CONF_THRESHOLD = 0.75
PICK_BY = "weighted_center"
EPS, MIN_POINTS, RANSAC_THRESH = 0.015, 80, 0.01
MAX_PX_DIST = 150.0
Z_MIN, Z_MAX = 0.05, 2.0
ROBOT_IP = "192.168.5.1"


# ------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------
def run_pipeline():
    """Run the full vision pipeline once. Same call as your original."""
    return run_full_pipeline(
        base_dir=base,
        yolo_weights=yolo_weights, sam_weights=sam_weights,
        rgb_path=rgb_path,
        camera=L515, name="seg_pptc", top_k=TOP_K,
        eps=EPS, min_points=MIN_POINTS, ransac_thresh=RANSAC_THRESH,
        max_px_dist=MAX_PX_DIST,
        do_sweep=False, save_overlay=True, visualize=False,
        conf_threshold=CONF_THRESHOLD,
        pick_by=PICK_BY,
        z_min=Z_MIN, z_max=Z_MAX,
    )


# ------------------------------------------------------------
# One iteration (same steps, same math, as your original run_one_liner)
# ------------------------------------------------------------
def run_one_iteration(robot, gripper, iter_idx=0):
    """correct_fold -> capture -> pipeline -> grasp. Returns True on success."""
    correct_fold(data_path)
    capture()

    out = run_pipeline()

    print("\n--- Pipeline Results ---")
    print(out["poses_df"].to_string(index=False))

    df = out["poses_df"]
    if df.empty or "center_u" not in df.columns or not df["center_u"].notna().any():
        print("\n[Warning] No confident pixel-center matches were found.")
        return False

    # --- exact original math, unchanged ---
    cols = [c for c in ["cluster", "det_idx", "det_px_dist",
                        "center_u", "center_v"] if c in df.columns]
    print("\n--- Pixel Center Coordinates ---")
    print(df[cols].to_string(index=False))

    center_u = df["center_u"].iloc[0]
    center_v = df["center_v"].iloc[0]
    z = df['cz'].iloc[0]
    base_z = (300 - (((z * 100) - 28) * 10))
    k = 1
    distance_error_scalar = k * (z**2)
    final_z = base_z - distance_error_scalar

    x, y = pixel_to_robot(center_u, center_v)

    # --- GRASP PLANNING MATH (original) ---
    ax, ay, az = df['ax'].iloc[0], df['ay'].iloc[0], df['az'].iloc[0]
    z_axis = np.array([ax, ay, az])

    R00, R10, R20 = df['R00'].iloc[0], df['R10'].iloc[0], df['R20'].iloc[0]
    x_axis = np.array([R00, R10, R20])

    y_axis = np.cross(z_axis, x_axis)
    y_norm = np.linalg.norm(y_axis)
    if y_norm > 1e-6:
        y_axis = y_axis / y_norm
    else:
        y_axis = np.array([0, 1, 0])

    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)

    rot_matrix = np.column_stack((x_axis, y_axis, z_axis))

    sy = np.sqrt(rot_matrix[0, 0]**2 + rot_matrix[1, 0]**2)
    if sy > 1e-6:
        rx = np.arctan2(rot_matrix[2, 1], rot_matrix[2, 2])
        ry = np.arctan2(-rot_matrix[2, 0], sy)
        rz = np.arctan2(rot_matrix[1, 0], rot_matrix[0, 0])
    else:
        rx = np.arctan2(-rot_matrix[1, 2], rot_matrix[1, 1])
        ry = np.arctan2(-rot_matrix[2, 0], sy)
        rz = 0

    rx_deg, ry_deg, rz_deg = np.degrees([rx, ry, rz])

    print(f"Target: X={x}, Y={y}, Z={final_z}, Rx={rx_deg:.1f}, Ry={ry_deg:.1f}, Rz={rz_deg:.1f}")

    get_part(robot, gripper, x, y, final_z, -177.1188, 0, rz_deg)
    return True


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
def main():
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)

    robot = Robot(ROBOT_IP)
    gripper = Gripper(robot)

    ok = 0
    for i in range(0, 10):
        try:
            if run_one_iteration(robot, gripper, iter_idx=i):
                ok += 1
        except Exception as e:
            print(f"[iter {i}] FAILED: {type(e).__name__}: {e}")
            continue

    print(f"\nDone: {ok}/10 successful iterations.")


if __name__ == "__main__":
    main()