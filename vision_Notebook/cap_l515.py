"""
capture_l515.py

One-shot aligned RGB + depth capture from an Intel RealSense L515.
Import and call capture() from main.py.
"""

import os
from datetime import datetime

import numpy as np
import cv2
import pyrealsense2 as rs
import open3d as o3d


def capture(
    save_dir="/Users/ITSum/Desktop/RealSenseD405/BinPickingProject/vision_Notebook/l515_callibration_25",
    max_depth_m=1.2,
    warmup_frames=30,
    visual_preset=5,        # 5 = SHORT_RANGE (right for a bin at 0.5-1.0 m)
    apply_filters=True,     # spatial + temporal + hole-fill
    timestamp_name=False,    # False -> always "0000" (overwrites)
):
    """
    Capture ONE aligned RGB + depth frame and save it.

    Writes to save_dir/:
        rgb_<ts>.png      8-bit color (1920x1080)
        depth_<ts>.png    16-bit raw depth (multiply by depth scale for meters)
        depth_<ts>.npy    raw depth array
        cloud_<ts>.ply    colored point cloud (meters, camera frame)

    Returns a dict with keys:
        "rgb", "depth_png", "depth_npy", "cloud"  -> file paths
        "depth_scale"  -> m per raw depth unit
        "n_points", "median_depth_m", "dropout_pct"
    """
    os.makedirs(save_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 1024, 768, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)

    profile = pipeline.start(config)
    try:
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()

        depth_scale = depth_sensor.get_depth_scale()
        print(f"Depth scale: {depth_scale} m/unit ({depth_scale * 1000:.3f} mm)")

        if visual_preset is not None and depth_sensor.supports(rs.option.visual_preset):
            depth_sensor.set_option(rs.option.visual_preset, visual_preset)
            print(f"Visual preset: {visual_preset}")

        align = rs.align(rs.stream.color)

        intr = profile.get_stream(rs.stream.color) \
                      .as_video_stream_profile().get_intrinsics()
        o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
            intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy
        )
        print(f"Intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} "
              f"cx={intr.ppx:.1f} cy={intr.ppy:.1f}")

        spatial = rs.spatial_filter() if apply_filters else None
        temporal = rs.temporal_filter() if apply_filters else None
        hole_fill = rs.hole_filling_filter() if apply_filters else None

        # Let auto-exposure and the LiDAR settle
        for _ in range(warmup_frames):
            pipeline.wait_for_frames()

        frames = align.process(pipeline.wait_for_frames())
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("Failed to get valid depth/color frames")

        if apply_filters:
            depth_frame = spatial.process(depth_frame)
            depth_frame = temporal.process(depth_frame)
            depth_frame = hole_fill.process(depth_frame)

        depth = np.asanyarray(depth_frame.get_data())   # uint16
        color = np.asanyarray(color_frame.get_data())   # uint8 BGR

        # --- Build point cloud ------------------------------------------------
        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(depth),
            depth_scale=1.0 / depth_scale,
            depth_trunc=max_depth_m,
            convert_rgb_to_intensity=False,
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intrinsics)
        pcd.transform([[1, 0, 0, 0],
                       [0, -1, 0, 0],
                       [0, 0, -1, 0],
                       [0, 0, 0, 1]])

        # --- Save ------------------------------------------------------------
        ts = "0000"
        paths = {
            "rgb":       f"{save_dir}/rgb_{ts}.png",
            "depth_png": f"{save_dir}/depth_{ts}.png",
            "depth_npy": f"{save_dir}/depth_{ts}.npy",
            "cloud":     f"{save_dir}/cloud_{ts}.ply",
        }
        cv2.imwrite(paths["rgb"], color)
        cv2.imwrite(paths["depth_png"], depth)
        np.save(paths["depth_npy"], depth)
        o3d.io.write_point_cloud(paths["cloud"], pcd)

        median_depth_m = float(np.median(depth[depth > 0]) * depth_scale) \
            if (depth > 0).any() else 0.0
        dropout_pct = 100.0 * (depth == 0).sum() / depth.size

        print(f"Saved frame {ts}: {len(pcd.points)} points "
              f"(median depth {median_depth_m:.3f} m, "
              f"dropout {dropout_pct:.1f}%)")

        return {
            **paths,
            "depth_scale": depth_scale,
            "n_points": len(pcd.points),
            "median_depth_m": median_depth_m,
            "dropout_pct": float(dropout_pct),
        }
    finally:
        pipeline.stop()


if __name__ == "__main__":
    capture()