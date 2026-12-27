"""
detection.py

Modular functions for:
  - YOLO detection + SAM segmentation
  - Depth masking + back-projection to point cloud
  - DBSCAN clustering + RANSAC cylinder pose fitting
  - Live detection visualization (cv2 windows)

Import these from main.py (see run_full_pipeline for a one-call entry point).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial.transform import Rotation as R
from pyransac3d import Cylinder
from ultralytics import YOLO, SAM


# ============================================================
# Camera model
# ============================================================
@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    unit_scale: float = 0.00025   # depth units -> meters (0.001 for mm)


# Defaults measured for your L515 — override if you re-calibrate
L515 = CameraIntrinsics(fx=1358.8, fy=1358.3, cx=971.5, cy=534.0)
D345 = CameraIntrinsics(fx=911.9, fy=911.5, cx=649.9, cy=367.9)

# ============================================================
# 1. Model loading
# ============================================================
def load_models(yolo_weights, sam_weights):
    """Load YOLO and SAM models once. Returns (yolo, sam)."""
    yolo = YOLO(str(yolo_weights))
    sam = SAM(str(sam_weights))
    return yolo, sam


# ============================================================
# 2. Detection + segmentation
# ============================================================
def detect_objects(yolo_model, image):
    """
    Run YOLO on a BGR image.

    Returns
    -------
    bboxes  : (N,4) int   -- [x_min, y_min, x_max, y_max]
    centers : (N,2) float -- sub-pixel bbox centers [u, v]
    confs   : (N,) float  -- confidences
    """
    results = yolo_model(image)

    bboxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    confs = results[0].boxes.conf.cpu().numpy()

    # Sub-pixel centers (do NOT truncate to int — we keep precision
    # so the CSV can reflect the true bbox midpoint).
    centers = np.empty((len(bboxes), 2), dtype=np.float64)
    for i, (x_min, y_min, x_max, y_max) in enumerate(bboxes):
        centers[i, 0] = (x_min + x_max) / 2.0   # u
        centers[i, 1] = (y_min + y_max) / 2.0   # v

    return bboxes, centers, confs


def segment_objects(sam_model, image, bboxes):
    """Run SAM given bboxes. Returns masks (N, H, W) uint8, values {0,255}."""
    sam_results = sam_model(image, bboxes=bboxes)
    r = sam_results[0]
    if r.masks is None:
        raise RuntimeError("SAM returned no masks")
    return (r.masks.data.cpu().numpy() * 255).astype(np.uint8)


def segment_image(yolo_model, sam_model, image, top_k=1):
    """
    Full YOLO->SAM pipeline for one frame.

    Returns
    -------
    top_masks    : (K, H, W) uint8  -- per-object masks, sorted by conf desc
    top_centers  : (K, 2) float     -- sub-pixel bbox centers for top-K objects
    top_confs    : (K,)             -- matching confidences
    combined_mask: (H, W) uint8     -- pixel-wise max over the top-K masks
    """
    bboxes, centers, confs = detect_objects(yolo_model, image)
    if len(bboxes) == 0:
        raise RuntimeError("no YOLO detections — nothing to segment")

    top_idx = np.argsort(confs)[::-1][:top_k]
    top_bboxes = bboxes[top_idx]
    top_centers = centers[top_idx]
    top_confs = confs[top_idx]

    top_masks = segment_objects(sam_model, image, top_bboxes)
    combined_mask = top_masks.max(axis=0) if top_masks.size else \
        np.zeros(image.shape[:2], dtype=np.uint8)

    return top_masks, top_centers, top_confs, combined_mask


# ============================================================
# 2b. Confidence + depth based part selection
# ============================================================
def select_closest_confident(masks, centers, confs, depth,
                             camera: CameraIntrinsics,
                             conf_threshold=0.85,
                             z_min=0.05, z_max=2.0,
                             verbose=True):
    """
    Given per-detection masks / centers / confidences and the full depth
    frame, pick the single detection that is:
        (a) at or above ``conf_threshold`` confidence, and
        (b) physically closest to the camera (smallest median Z inside
            its mask).

    Returns
    -------
    chosen_idx : int or None
        Index into the input arrays of the chosen detection, or None
        if nothing met the confidence threshold.
    info : dict
        Per-detection diagnostics: conf, n_masked_px, median_z.
        Also sets info["fallback"] = True if the only confident
        candidates had no valid depth and we fell back to
        highest-confidence selection.
    """
    n = len(confs)
    info = {
        "conf": np.asarray(confs, dtype=float),
        "n_px": np.zeros(n, dtype=int),
        "median_z": np.full(n, np.inf),
        "fallback": False,
    }

    if n == 0:
        return None, info

    for i in range(n):
        m = masks[i] > 0
        if m.shape != depth.shape:
            m = cv2.resize(m.astype(np.uint8),
                           (depth.shape[1], depth.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
        z = depth[m].astype(np.float32) * camera.unit_scale
        valid = z[np.isfinite(z) & (z > z_min) & (z < z_max)]
        info["n_px"][i] = int(valid.size)
        if valid.size > 0:
            info["median_z"][i] = float(np.median(valid))

    # Confidence gate first.
    candidates = np.where(info["conf"] >= conf_threshold)[0]

    if verbose:
        for i in range(n):
            print(f"  [select] det {i}: conf={info['conf'][i]:.3f} "
                  f"px={info['n_px'][i]:5d} "
                  f"median_z={info['median_z'][i]:.3f} m")

    if candidates.size == 0:
        if verbose:
            print(f"  [select] no detections >= {conf_threshold:.2f} "
                  f"confidence — nothing to pick")
        return None, info

    # Among confident candidates, take the smallest median Z.
    best = candidates[np.argmin(info["median_z"][candidates])]
    if not np.isfinite(info["median_z"][best]):
        if verbose:
            print("  [select] confident candidates had no valid depth "
                  "— falling back to highest-confidence detection")
        info["fallback"] = True
        best = candidates[np.argmax(info["conf"][candidates])]

    if verbose:
        print(f"  [select] CHOSEN det {best} "
              f"(conf={info['conf'][best]:.3f}, "
              f"median_z={info['median_z'][best]:.3f} m)")
    return int(best), info


def select_weighted_center(masks, centers, confs, depth, camera: CameraIntrinsics,
                           conf_threshold=0.85, z_min=0.05, z_max=2.0,
                           z_target=0.4,           # preferred working depth (m)
                           z_tolerance=0.5,        # depth falloff scale
                           conf_weight=0.25,
                           center_weight=0.25,
                           depth_weight=0.5,       # > center_weight
                           img_shape=(1920, 1080), verbose=True):
    """
    Selects a part based on a blend of confidence, proximity to image center,
    and depth validity/closeness to a target working distance.
    Depth is given the highest weight by default.

    NOTE: the three weights are renormalized to sum to 1 internally, so
    only their ratios matter. depth_weight > center_weight yields a
    depth-dominant score.
    """
    n = len(confs)
    if n == 0:
        return None, None

    img_cx, img_cy = img_shape[1] / 2.0, img_shape[0] / 2.0
    max_dist = np.sqrt(img_cx**2 + img_cy**2)

    # Normalize weights so they sum to 1 (ratios matter, not absolutes)
    wsum = conf_weight + center_weight + depth_weight
    if wsum <= 0:
        raise ValueError("weights must sum to a positive value")
    conf_weight   /= wsum
    center_weight /= wsum
    depth_weight  /= wsum

    best_idx = None
    best_score = -1.0

    info = {"conf": confs, "median_z": np.full(n, np.inf),
            "score": np.zeros(n), "center_score": np.zeros(n),
            "depth_score": np.zeros(n),
            "weights": (conf_weight, center_weight, depth_weight)}

    for i in range(n):
        # 1. Depth validity
        m = masks[i] > 0
        if m.shape != depth.shape:
            m = cv2.resize(m.astype(np.uint8),
                           (depth.shape[1], depth.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
        z = depth[m].astype(np.float32) * camera.unit_scale
        valid = z[np.isfinite(z) & (z > z_min) & (z < z_max)]

        if valid.size == 0:
            continue

        med_z = float(np.median(valid))
        info["median_z"][i] = med_z

        # 2. Depth score: 1.0 at z_target, decaying with |z - z_target|.
        depth_score = np.exp(-abs(med_z - z_target) / z_tolerance)
        info["depth_score"][i] = depth_score

        # 3. Center proximity score (1.0 = center, 0.0 = corner)
        u, v = centers[i]
        dist = np.sqrt((u - img_cx)**2 + (v - img_cy)**2)
        center_score = 1.0 - (dist / max_dist)
        info["center_score"][i] = center_score

        # 4. Combined weighted score (depth dominant by default)
        combined_score = (conf_weight   * confs[i] +
                          center_weight * center_score +
                          depth_weight  * depth_score)
        info["score"][i] = combined_score

        # 5. Hard confidence gate
        if confs[i] >= conf_threshold:
            if combined_score > best_score:
                best_score = combined_score
                best_idx = i

        if verbose:
            print(f"  [select] det {i}: conf={confs[i]:.3f} "
                  f"z={med_z:.3f} z_score={depth_score:.3f} "
                  f"dist={dist:.0f}px c_score={center_score:.3f} "
                  f"score={combined_score:.3f}")

    if best_idx is None:
        if verbose:
            print(f"  [select] no detections met confidence threshold ({conf_threshold})")
        return None, info

    if verbose:
        print(f"  [select] CHOSEN det {best_idx} (score={best_score:.3f})")

    return int(best_idx), info


# ============================================================
# 3. Depth I/O
# ============================================================
def find_depth_file(folder, exclude=("rgb", "color")):
    """Find a depth image in a folder. Returns Path or None."""
    folder = Path(folder)
    patterns = [
        "depth_*.png", "depth_*.npy", "depth_*.tiff", "depth_*.tif",
        "*depth*.png", "*depth*.npy", "*depth*.tiff",
    ]
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0]
    for p in sorted(folder.glob("*.png")):
        if not any(x in p.name.lower() for x in exclude):
            return p
    return None


def load_depth(path, verbose=True):
    """Load a depth frame preserving 16-bit. Warns on non-uint16 dtypes."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        depth = np.load(path)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise IOError(f"could not read depth file: {path}")
    if verbose and depth.dtype != np.uint16:
        print(f"[depth] WARNING: expected uint16 (mm), got {depth.dtype}. "
              f"Verify units before trusting scale.")
    if verbose:
        print(f"[depth] {path.name} dtype={depth.dtype} shape={depth.shape} "
              f"min={depth.min()} max={depth.max()} std={depth.std():.2f}")
    return depth


# ============================================================
# 4. Mask -> depth -> point cloud
# ============================================================
def apply_mask_to_depth(mask, depth):
    """Set depth=0 wherever mask is 0. Resizes mask to depth resolution if needed."""
    m = mask > 0
    if m.shape != depth.shape:
        m = cv2.resize(m.astype(np.uint8),
                       (depth.shape[1], depth.shape[0]),
                       interpolation=cv2.INTER_NEAREST) > 0
    return np.where(m, depth, 0)


def depth_to_points(depth_seg, camera: CameraIntrinsics,
                    z_min=0.05, z_max=2.0):
    """Back-project a segmented depth map to (N,3) float64 points in meters."""
    fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
    H, W = depth_seg.shape
    z = depth_seg.astype(np.float32) * camera.unit_scale
    valid = np.isfinite(z) & (z > z_min) & (z < z_max)

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x[valid], y[valid], z[valid]], axis=1).astype(np.float64)


def points_to_pcd(pts, color_by_z=False):
    """Wrap an (N,3) numpy array in an Open3D PointCloud."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if color_by_z and len(pts):
        zn = (pts[:, 2] - pts[:, 2].min()) / (np.ptp(pts[:, 2]) + 1e-9)
        pcd.colors = o3d.utility.Vector3dVector(
            np.stack([zn, 1 - zn, 0 * zn], axis=1))
    return pcd


def save_point_cloud(pcd, out_path, overwrite=True):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and out_path.exists():
        return out_path
    ok = o3d.io.write_point_cloud(str(out_path), pcd)
    if not ok:
        raise IOError(f"write_point_cloud failed for {out_path}")
    return out_path


def visualize_point_cloud(pcd, window_name="point cloud",
                          width=1280, height=720):
    """Blocking Open3D viewer. Skip on headless machines."""
    o3d.visualization.draw_geometries([pcd], window_name=window_name,
                                      width=width, height=height)


# ============================================================
# 4b. Live detection visualization
# ============================================================
def visualize_detections(rgb, bboxes, centers, confs, masks=None,
                         chosen_idx=None,
                         window_name="detections",
                         show_masks=True,
                         save_path=None,
                         wait_ms=1,
                         box_color=(0, 200, 0),
                         chosen_color=(0, 255, 0),
                         rejected_color=(0, 0, 255),
                         thickness=2):
    """
    Live overlay of YOLO detections (+ optional SAM masks) on the RGB frame.

    Designed to be called inside the pipeline loop — cheap, non-blocking,
    and safe to call with wait_ms=1 so the live view keeps updating while
    the rest of the pipeline runs.
    """
    if rgb is None:
        return None

    H, W = rgb.shape[:2]
    canvas = rgb.copy()
    n = len(confs) if confs is not None else 0

    # --- mask tint (only when masks are available) -------------------
    if show_masks and masks is not None:
        for i in range(min(n, len(masks))):
            if masks[i] is None:
                continue
            m = masks[i] > 0
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H),
                               interpolation=cv2.INTER_NEAREST) > 0
            if i == chosen_idx:
                tint = np.array(chosen_color, dtype=np.uint8)
                alpha = 0.35
            else:
                tint = np.array(rejected_color, dtype=np.uint8)
                alpha = 0.18
            canvas[m] = (canvas[m].astype(np.float32) * (1 - alpha)
                         + tint.astype(np.float32) * alpha).astype(np.uint8)

    # --- bounding boxes + labels --------------------------------------
    for i in range(n):
        x1, y1, x2, y2 = map(int, bboxes[i][:4])
        is_chosen = (i == chosen_idx)
        color = chosen_color if is_chosen else box_color
        thick = thickness + (1 if is_chosen else 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)

        # center dot
        cu, cv_ = int(round(centers[i][0])), int(round(centers[i][1]))
        cv2.circle(canvas, (cu, cv_), 4, color, -1)
        cv2.circle(canvas, (cu, cv_), 4, (255, 255, 255), 1)

        # label with confidence + chosen marker
        tag = f"#{i} {float(confs[i]):.2f}"
        if is_chosen:
            tag += "  <CHOSEN>"

        # text backdrop for readability
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 6, ty + 2),
                      (0, 0, 0), -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # --- HUD ---------------------------------------------------------
    hud = f"detections={n}"
    if chosen_idx is not None:
        hud += f"  chosen=#{chosen_idx}"
    cv2.rectangle(canvas, (0, 0), (260, 24), (0, 0, 0), -1)
    cv2.putText(canvas, hud, (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1,
                cv2.LINE_AA)

    if save_path:
        cv2.imwrite(save_path, canvas)

    try:
        cv2.imshow(window_name, canvas)
        cv2.waitKey(wait_ms)
    except cv2.error:
        pass  # headless

    return canvas


# ============================================================
# 5. One-shot per-frame pipeline
# ============================================================
def process_frame(yolo_model, sam_model, image, depth, camera: CameraIntrinsics,
                  out_dir, name="frame", top_k=1,
                  z_min=0.05, z_max=2.0,
                  save_masks=True, save_ply=True, verbose=True,
                  conf_threshold=None, pick_by=None,
                  conf_weight=0.25, center_weight=0.25, depth_weight=0.5,
                  z_target=0.4, z_tolerance=0.5,
                  show_detections=False,
                  detection_wait_ms=1,
                  det_save_path=None):
    """
    End-to-end per-frame pipeline.

    Parameters
    ----------
    pick_by : str or None
        None                 -> top_k by confidence
        "closest"            -> keep the closest detection above conf
        "weighted_center"    -> blend of conf + center + depth (depth dominant)
        When pick_by is set, top_k is ignored (a single detection is kept).

    conf_weight, center_weight, depth_weight : float
        Weights for select_weighted_center (renormalized internally).
        Only used when pick_by == "weighted_center".

    z_target, z_tolerance : float
        Preferred depth and falloff scale for the depth score.

    show_detections : bool
        If True, opens two live cv2 windows during processing:
          - "detect[<name>] raw"    : YOLO boxes before SAM/selection
          - "detect[<name>] chosen" : boxes + SAM mask tints, chosen = green
        Safe to enable in a loop (wait_ms=detection_wait_ms so it
        doesn't block). Silently no-ops on headless machines.

    detection_wait_ms : int
        cv2.waitKey delay for the live windows. 1 = non-blocking-ish.
        0 = block until a key press (useful for single-frame inspection).

    det_save_path : str | None
        If given, saves the raw detection view here and the chosen view
        to "<stem>_chosen<suffix>" alongside it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(depth, (str, Path)):
        depth = load_depth(depth, verbose=verbose)

    # --- detection + segmentation (all detections, not just top_k) ----
    bboxes, centers, confs = detect_objects(yolo_model, image)
    if len(bboxes) == 0:
        raise RuntimeError("no YOLO detections — nothing to segment")

    # LIVE: show raw YOLO boxes before SAM/selection
    if show_detections:
        visualize_detections(
            image, bboxes, centers, confs,
            masks=None, chosen_idx=None,
            window_name=f"detect[{name}] raw",
            show_masks=False,
            save_path=det_save_path,
            wait_ms=detection_wait_ms,
        )

    all_masks = segment_objects(sam_model, image, bboxes)

    # --- pick which detection(s) to keep ------------------------------
    selection_info = None
    chosen = None

    if pick_by in ("closest", "weighted_center") and top_k != 1:
        if verbose:
            print(f"[warn] top_k={top_k} ignored when pick_by={pick_by} "
                  f"(a single detection is kept)")

    if pick_by == "closest":
        if conf_threshold is None:
            conf_threshold = 0.85
        chosen, selection_info = select_closest_confident(
            all_masks, centers, confs, depth, camera,
            conf_threshold=conf_threshold,
            z_min=z_min, z_max=z_max,
            verbose=verbose,
        )
        if chosen is None:
            raise RuntimeError(f"no detection met conf>={conf_threshold:.2f}")
        keep = np.array([chosen])

    elif pick_by == "weighted_center":
        if conf_threshold is None:
            conf_threshold = 0.85
        chosen, selection_info = select_weighted_center(
            all_masks, centers, confs, depth, camera,
            conf_threshold=conf_threshold, z_min=z_min, z_max=z_max,
            z_target=z_target, z_tolerance=z_tolerance,
            conf_weight=conf_weight,
            center_weight=center_weight,
            depth_weight=depth_weight,
            img_shape=image.shape[:2], verbose=verbose,
        )
        if chosen is None:
            raise RuntimeError(f"no detection met conf>={conf_threshold:.2f}")
        keep = np.array([chosen])

    else:
        # original: top_k by confidence
        keep = np.argsort(confs)[::-1][:top_k]
        chosen = int(keep[0]) if len(keep) else None

    # LIVE: show masks + chosen highlight
    if show_detections:
        chosen_save = None
        if det_save_path:
            p = Path(det_save_path)
            chosen_save = str(p.with_name(f"{p.stem}_chosen{p.suffix}"))
        visualize_detections(
            image, bboxes, centers, confs,
            masks=all_masks, chosen_idx=chosen,
            window_name=f"detect[{name}] chosen",
            show_masks=True,
            save_path=chosen_save,
            wait_ms=detection_wait_ms,
        )

    # --- build the kept subset ---------------------------------------
    top_masks   = all_masks[keep]
    top_centers = centers[keep]
    top_confs   = confs[keep]
    combined_mask = top_masks.max(axis=0) if top_masks.size else \
        np.zeros(depth.shape[:2], dtype=np.uint8)

    if verbose:
        print(f"[segment] kept {len(top_confs)} detections "
              f"(mode={pick_by or 'top_k'}) "
              f"conf={[f'{c:.3f}' for c in top_confs]}")

    if save_masks:
        np.save(out_dir / f"{name}_combined_mask.npy", combined_mask)
        for i, m in enumerate(top_masks):
            np.save(out_dir / f"{name}_top_mask_{i}.npy", m)

    depth_seg = apply_mask_to_depth(combined_mask, depth)
    nz = int(np.count_nonzero(depth_seg))
    if verbose:
        print(f"[depth]   segmented px: {nz}")
    if nz < 100:
        raise RuntimeError("segmented depth is empty — mask/depth mismatch?")
    if depth_seg[depth_seg > 0].std() < 1.0:
        raise RuntimeError("segmented depth is constant — wrong file or units?")

    pts = depth_to_points(depth_seg, camera, z_min=z_min, z_max=z_max)
    if len(pts) == 0:
        raise RuntimeError("back-projection produced 0 points")

    pcd = points_to_pcd(pts, color_by_z=True)

    # --- down-sample before saving ---
    # 3mm voxel size reduces points massively while keeping shape
    original_points = len(pcd.points)
    pcd = pcd.voxel_down_sample(voxel_size=0.003)

    if verbose:
        print(f"[downsample] {original_points} -> {len(pcd.points)} points")

    ply_path = None
    if save_ply:
        ply_path = save_point_cloud(pcd, out_dir / f"{name}.ply")
        if verbose:
            print(f"[save]    {ply_path} "
                  f"({ply_path.stat().st_size} bytes)")

    return dict(
        top_masks=top_masks,
        top_centers=top_centers,
        top_confs=top_confs,
        combined_mask=combined_mask,
        depth_seg=depth_seg,
        points=pts,
        pcd=pcd,
        ply_path=ply_path,
        selection_info=selection_info,
    )


# ============================================================
# 6. Clustering + cylinder pose
# ============================================================
def cluster_cloud(pcd, eps=0.015, min_points=80, voxel=0.003):
    """
    DBSCAN clustering. Voxel down-sampling is done in process_frame,
    so we only apply statistical outlier removal here.
    """
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    return pcd, labels


def fit_cylinder_pose(pts, thresh=0.01, max_iter=1000,
                      min_pts=50, min_inliers=30,
                      max_inlier_ratio=0.99,
                      radius_min=0.005, radius_max=0.05,
                      return_reason=False):
    """
    RANSAC-fit a cylinder to a cluster. Returns a pose dict or None.

    Includes sanity gates that reject degenerate fits:
      - too few points / inliers
      - radius outside the physically plausible range
      - near-100% inlier ratio on a non-trivial cloud (trivial fit)

    Set the guards to None to disable any individual check.

    If return_reason=True, returns (pose_or_None, reason_str).
    """
    def _fail(msg):
        return (None, msg) if return_reason else None

    if len(pts) < min_pts:
        return _fail(f"too few points ({len(pts)} < {min_pts})")

    cyl = Cylinder()
    axis, center, radius, inliers = cyl.fit(pts, thresh=thresh,
                                            maxIteration=max_iter)
    if inliers is None or len(inliers) < min_inliers or radius <= 0:
        return _fail(f"RANSAC rejected (inliers={0 if inliers is None else len(inliers)}, "
                     f"r={radius:.4f})")

    n_pts = int(len(pts))
    n_inl = int(len(inliers))
    inlier_ratio = n_inl / max(n_pts, 1)

    # --- sanity gates -------------------------------------------------
    if radius_min is not None and radius < radius_min:
        return _fail(f"radius {radius:.4f} < radius_min {radius_min}")
    if radius_max is not None and radius > radius_max:
        return _fail(f"radius {radius:.4f} > radius_max {radius_max}")
    if (max_inlier_ratio is not None
            and n_pts > 50
            and inlier_ratio > max_inlier_ratio):
        return _fail(f"inlier_ratio {inlier_ratio:.2f} > max {max_inlier_ratio}")

    # --- normalize axis ----------------------------------------------
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return _fail("axis norm ~0")
    axis = axis / n

    # sign-normalize so the pose is consistent across parts
    if axis[2] < 0 or (abs(axis[2]) < 1e-6 and axis[0] < 0):
        axis = -axis

    center = np.asarray(center, dtype=float)
    inlier_pts = pts[inliers]
    centroid = inlier_pts.mean(axis=0)

    # reference point: projection of inlier centroid onto the axis
    t = float(np.dot(centroid - center, axis))
    axis_point = center + t * axis

    # --- orthonormal frame with z = cylinder axis --------------------
    z_axis = axis
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    nx = np.linalg.norm(x_axis)
    if nx < 1e-6:
        ref = np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(ref, z_axis)
        nx = np.linalg.norm(x_axis)
        if nx < 1e-6:
            return _fail("could not build orthonormal frame")
    x_axis = x_axis / nx
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    quat = R.from_matrix(rot).as_quat()

    pose = dict(
        position=axis_point,
        axis=axis,
        rotation=rot,
        quat=quat,
        radius=float(radius),
        n_inliers=n_inl,
        n_points=n_pts,
        inlier_ratio=float(inlier_ratio),
        centroid=centroid,
        ransac_center=center,
    )
    return (pose, "ok") if return_reason else pose


def process_ply(ply_path, eps=0.015, min_points=80, thresh=0.01,
                save_overlay=True, verbose=True):
    """Cluster a PLY and fit a cylinder per cluster. Returns a list of row dicts."""
    ply_path = Path(ply_path)
    pcd = o3d.io.read_point_cloud(str(ply_path))
    if len(pcd.points) == 0:
        if verbose:
            print(f"[skip] empty cloud: {ply_path}")
        return []

    cloud, labels = cluster_cloud(pcd, eps=eps, min_points=min_points)
    pts_all = np.asarray(cloud.points)
    cluster_ids = [c for c in sorted(set(labels)) if c >= 0]

    if verbose:
        print(f"{ply_path.name}: {len(pts_all)} pts, "
              f"{len(cluster_ids)} clusters (eps={eps}, min_points={min_points})")

    rows = []
    overlay = o3d.geometry.PointCloud()

    for cid in cluster_ids:
        pts = pts_all[labels == cid]
        pose, reason = fit_cylinder_pose(pts, thresh=thresh,
                                         return_reason=True)
        if pose is None:
            if verbose:
                print(f"  cluster {cid:2d} ({len(pts):5d} pts): "
                      f"fit FAILED ({reason})")
            continue

        if verbose:
            print(f"  cluster {cid:2d} ({len(pts):5d} pts): "
                  f"r={pose['radius']:.4f} m  "
                  f"inl={pose['inlier_ratio']*100:.1f}%  "
                  f"axis={pose['axis'].round(3)}")

        row = dict(
            file=ply_path.name, cluster=cid,
            n_points=pose["n_points"], n_inliers=pose["n_inliers"],
            inlier_ratio=pose["inlier_ratio"], radius_m=pose["radius"],
            px=pose["position"][0], py=pose["position"][1],
            pz=pose["position"][2],
            cx=pose["centroid"][0], cy=pose["centroid"][1],
            cz=pose["centroid"][2],
            ax=pose["axis"][0], ay=pose["axis"][1], az=pose["axis"][2],
            qx=pose["quat"][0], qy=pose["quat"][1],
            qz=pose["quat"][2], qw=pose["quat"][3],
        )
        for r in range(3):
            for c in range(3):
                row[f"R{r}{c}"] = pose["rotation"][r, c]
        rows.append(row)

        if save_overlay:
            cpcd = o3d.geometry.PointCloud()
            cpcd.points = o3d.utility.Vector3dVector(pts)
            cpcd.paint_uniform_color([0.2, 0.8, 0.2])
            overlay += cpcd

    if save_overlay and len(overlay.points):
        out = ply_path.with_name(f"ransac_clusters_{ply_path.stem}.ply")
        o3d.io.write_point_cloud(str(out), overlay)
        if verbose:
            print(f"  overlay -> {out.name}")

    return rows


# ============================================================
# 7. DBSCAN sweep (for tuning eps/min_points)
# ============================================================
def sweep_dbscan(ply_path, eps_list, mp_list, voxel=0.003):
    """
    Try combinations of eps/min_points. Returns a list of result dicts.

    Applies the same preprocessing as cluster_cloud (voxel + statistical
    outlier removal), so the eps/mp you pick here transfers directly to
    process_ply(). Set voxel=0 to sweep the raw cloud.
    """
    pcd = o3d.io.read_point_cloud(str(ply_path))
    if len(pcd.points) == 0:
        raise RuntimeError(f"empty cloud: {ply_path}")
    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    results = []
    for eps in eps_list:
        for mp in mp_list:
            labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=mp))
            ids = [int(l) for l in set(labels) if l >= 0]
            sizes = sorted([int((labels == l).sum()) for l in ids], reverse=True)
            noise = int((labels == -1).sum())
            results.append(dict(
                eps=eps, min_points=mp,
                n_clusters=len(ids), noise=noise,
                sizes_top10=sizes[:10],
            ))
    return results


def print_sweep(results):
    for r in results:
        print(f"eps={r['eps']:.3f} mp={r['min_points']:3d} -> "
              f"{r['n_clusters']:2d} clusters | noise={r['noise']:5d} | "
              f"top10={r['sizes_top10']}")


# ============================================================
# 8. Save poses (with pixel centers matched by re-projection)
# ============================================================
def save_poses_to_csv(rows, csv_path, centers=None,
                      camera: CameraIntrinsics = L515,
                      max_px_dist: Optional[float] = None,
                      verbose: bool = True):
    """
    Write pose rows to CSV, attaching a YOLO pixel center to each row
    by re-projecting the cluster's 3D centroid back to pixel space.

    If centers is None, the det_idx / det_px_dist / center_u / center_v
    columns are not added at all.
    """
    csv_path = Path(csv_path)
    df = pd.DataFrame(rows)
    if df.empty:
        print("[csv] no rows — nothing written")
        return df, None

    if centers is not None and len(centers) > 0:
        for row in rows:
            row["det_idx"] = None
            row["det_px_dist"] = None
            row["center_u"] = None
            row["center_v"] = None

        centers_arr = np.asarray(centers, dtype=float).reshape(-1, 2)
        for row in rows:
            X, Y, Z = row.get("cx"), row.get("cy"), row.get("cz")
            if X is None or Y is None or Z is None:
                continue
            if not (np.isfinite(X) and np.isfinite(Y) and np.isfinite(Z)) or Z <= 0:
                continue
            u = camera.fx * X / Z + camera.cx
            v = camera.fy * Y / Z + camera.cy
            d = np.hypot(centers_arr[:, 0] - u, centers_arr[:, 1] - v)
            j = int(np.argmin(d))
            row["det_idx"] = j
            row["det_px_dist"] = float(d[j])
            if max_px_dist is None or d[j] <= max_px_dist:
                row["center_u"] = float(centers_arr[j, 0])
                row["center_v"] = float(centers_arr[j, 1])
            elif verbose:
                print(f"[csv] cluster {row.get('cluster')}: nearest "
                      f"detection {j} is {d[j]:.1f} px away "
                      f"(> max_px_dist={max_px_dist}); leaving center blank")

        df = pd.DataFrame(rows)
        front_order = ["det_idx", "det_px_dist", "center_u", "center_v"]
        other = [c for c in df.columns if c not in front_order]
        df = df[front_order + other]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    if verbose:
        print(f"[csv] wrote {csv_path} ({len(df)} rows)")
    return df, csv_path


# ============================================================
# 9. Full pipeline end-to-end
# ============================================================
def run_full_pipeline(base_dir, yolo_weights, sam_weights,
                      rgb_path=None, depth_path=None,
                      camera: CameraIntrinsics = L515,
                      name="frame", top_k=1,
                      eps=0.015, min_points=80, ransac_thresh=0.01,
                      do_sweep=False, save_overlay=True,
                      visualize=False,
                      max_px_dist: Optional[float] = 150.0,
                      verbose: bool = True,
                      conf_threshold: Optional[float] = None,
                      pick_by: Optional[str] = None,
                      z_min: float = 0.05,
                      z_max: float = 2.0,
                      conf_weight: float = 0.25,
                      center_weight: float = 0.25,
                      depth_weight: float = 0.5,
                      z_target: float = 0.4,
                      z_tolerance: float = 0.5,
                      show_detections: bool = False,
                      detection_wait_ms: int = 1,
                      det_save_path: Optional[str] = None):
    """
    Runs the entire pipeline and returns a summary dict.

    See process_frame for selection / visualization parameter docs.
    """
    base = Path(base_dir)
    rgb_path = Path(rgb_path) if rgb_path else base / "rgb_0000.png"

    image = cv2.imread(str(rgb_path))
    if image is None:
        raise IOError(f"could not read {rgb_path}")

    if depth_path is None:
        depth_path = find_depth_file(base)
    if depth_path is None:
        raise IOError(f"no depth file in {base}")
    depth = load_depth(depth_path, verbose=verbose)

    yolo, sam = load_models(yolo_weights, sam_weights)

    frame = process_frame(yolo, sam, image, depth, camera,
                          out_dir=base, name=name, top_k=top_k,
                          z_min=z_min, z_max=z_max,
                          verbose=verbose,
                          conf_threshold=conf_threshold,
                          pick_by=pick_by,
                          conf_weight=conf_weight,
                          center_weight=center_weight,
                          depth_weight=depth_weight,
                          z_target=z_target, z_tolerance=z_tolerance,
                          show_detections=show_detections,
                          detection_wait_ms=detection_wait_ms,
                          det_save_path=det_save_path)
    ply_path = frame["ply_path"]

    if visualize:
        visualize_point_cloud(frame["pcd"])

    sweep = None
    if do_sweep:
        sweep = sweep_dbscan(ply_path,
                             eps_list=[0.005, 0.010, 0.015, 0.020, 0.025],
                             mp_list=[40, 60, 80, 100])
        print_sweep(sweep)

    rows = process_ply(ply_path, eps=eps, min_points=min_points,
                       thresh=ransac_thresh, save_overlay=save_overlay,
                       verbose=verbose)

    centers = frame.get("top_centers", None)

    df, csv_path = save_poses_to_csv(
        rows,
        base / f"{ply_path.stem}_poses.csv",
        centers=centers,
        camera=camera,
        max_px_dist=max_px_dist,
        verbose=verbose,
    )

    return dict(
        ply_path=ply_path,
        sweep=sweep,
        poses_df=df,
        poses_csv=csv_path,
        frame=frame,
        z_min=z_min,
        z_max=z_max,
        conf_threshold=conf_threshold,
        pick_by=pick_by,
    )