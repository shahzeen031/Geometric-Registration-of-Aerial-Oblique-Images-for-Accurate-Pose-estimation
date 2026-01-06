#!/usr/bin/env python3
"""
Estimate Camera Poses from MST Graph using RootSIFT Features

This script:
1. Loads MST expansion graph
2. Loads RootSIFT features for each image
3. Matches features on MST edges
4. Estimates Essential matrix with RANSAC
5. Recovers relative poses (R, t)
6. Chains poses along MST to get global poses
7. Aligns to GPS/IMU metadata
8. Evaluates pose accuracy
"""

import numpy as np
import cv2
import networkx as nx
import json
import csv
import os
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm
from scipy.spatial.transform import Rotation
from scipy.linalg import orthogonal_procrustes
import argparse
import time


def load_features(features_dir: Path, image_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load RootSIFT features for an image.
    
    Returns:
        keypoints_xy: (N, 2) pixel coordinates
        descriptors: (N, 128) RootSIFT descriptors
        scores: (N,) keypoint scores
    """
    feature_file = features_dir / f"{Path(image_name).stem}.npz"
    if not feature_file.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_file}")
    
    data = np.load(feature_file)
    return data['keypoints_xy'], data['descriptors'], data['scores']


def match_features(desc1: np.ndarray, desc2: np.ndarray, ratio_thresh: float = 0.75, mutual_check: bool = True) -> np.ndarray:
    """
    Match RootSIFT descriptors using KNN + Lowe ratio test + mutual consistency.
    
    Args:
        desc1: (N1, 128) descriptors for image 1
        desc2: (N2, 128) descriptors for image 2
        ratio_thresh: Lowe ratio threshold
        mutual_check: If True, apply mutual nearest neighbor check
    
    Returns:
        matches: (M, 2) array of match indices [idx1, idx2]
    """
    if len(desc1) == 0 or len(desc2) == 0:
        return np.empty((0, 2), dtype=np.int32)
    
    # Use BFMatcher with L2 distance (RootSIFT is L2-normalized)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    
    # KNN match with k=2
    matches_knn = bf.knnMatch(desc1, desc2, k=2)
    
    # Apply Lowe ratio test
    good_matches = []
    for match_pair in matches_knn:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append([m.queryIdx, m.trainIdx])
    
    if len(good_matches) == 0:
        return np.empty((0, 2), dtype=np.int32)
    
    matches = np.array(good_matches, dtype=np.int32)
    
    # Apply mutual consistency check (recommended)
    if mutual_check:
        # Match in reverse direction
        matches_reverse = bf.knnMatch(desc2, desc1, k=1)
        
        # Build reverse mapping: desc2_idx -> desc1_idx
        reverse_map = {}
        for match_list in matches_reverse:
            if len(match_list) > 0:
                m = match_list[0]
                reverse_map[m.queryIdx] = m.trainIdx
        
        # Keep only mutual matches
        mutual_matches = []
        for idx1, idx2 in matches:
            if idx2 in reverse_map and reverse_map[idx2] == idx1:
                mutual_matches.append([idx1, idx2])
        
        if len(mutual_matches) == 0:
            return np.empty((0, 2), dtype=np.int32)
        
        return np.array(mutual_matches, dtype=np.int32)
    
    return matches


def estimate_essential_matrix(
    kpts1: np.ndarray, 
    kpts2: np.ndarray, 
    matches: np.ndarray,
    K: np.ndarray,
    ransac_thresh: float = 1.5,
    confidence: float = 0.999,
    min_inliers: int = 50
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    """
    Estimate Essential matrix using RANSAC.
    
    FIXED: Use pixel coordinates directly with K (not pre-normalized).
    
    Args:
        kpts1: (N1, 2) keypoints in image 1 (pixel coordinates)
        kpts2: (N2, 2) keypoints in image 2 (pixel coordinates)
        matches: (M, 2) match indices
        K: (3, 3) camera intrinsic matrix
        ransac_thresh: RANSAC threshold in pixels
        confidence: RANSAC confidence
        min_inliers: Minimum number of inliers required
    
    Returns:
        E: (3, 3) Essential matrix or None
        inlier_mask: (M,) boolean mask or None
        num_inliers: Number of inliers
    """
    if len(matches) < min_inliers:
        return None, None, 0
    
    # Extract matched points (pixel coordinates)
    pts1 = kpts1[matches[:, 0]].astype(np.float32)
    pts2 = kpts2[matches[:, 1]].astype(np.float32)
    
    # FIXED: Use pixel coordinates directly with K
    # OpenCV findEssentialMat handles normalization internally when K is provided
    E, inlier_mask = cv2.findEssentialMat(
        pts1,
        pts2,
        K,
        method=cv2.RANSAC,
        prob=confidence,
        threshold=ransac_thresh,
        maxIters=2000
    )
    
    if E is None:
        return None, None, 0
    
    num_inliers = int(inlier_mask.ravel().astype(bool).sum())
    
    if num_inliers < min_inliers:
        return None, None, num_inliers
    
    return E, inlier_mask, num_inliers


def recover_pose(
    E: np.ndarray,
    kpts1: np.ndarray,
    kpts2: np.ndarray,
    matches: np.ndarray,
    inlier_mask: np.ndarray,
    K: np.ndarray
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
    """
    Recover relative pose (R, t) from Essential matrix.
    
    FIXED: Use pixel coordinates directly with K.
    
    Returns:
        R: (3, 3) rotation matrix or None
        t: (3, 1) translation unit vector or None
        num_inliers: Number of inliers after pose recovery
    """
    # Extract inlier matches
    inlier_matches = matches[inlier_mask.ravel() == 1]
    if len(inlier_matches) == 0:
        return None, None, 0
    
    pts1 = kpts1[inlier_matches[:, 0]].astype(np.float32)
    pts2 = kpts2[inlier_matches[:, 1]].astype(np.float32)
    
    # FIXED: Use pixel coordinates directly with K
    # OpenCV recoverPose handles normalization internally when K is provided
    # Don't pass mask since we've already filtered to inliers
    _, R, t, inlier_mask_pose = cv2.recoverPose(E, pts1, pts2, K)
    
    num_inliers = int(inlier_mask_pose.ravel().astype(bool).sum())
    
    if num_inliers == 0:
        return None, None, 0
    
    # Normalize translation to unit vector
    t_norm = t / (np.linalg.norm(t) + 1e-8)
    
    return R, t_norm, num_inliers


def load_camera_intrinsics(intrinsics_file: str) -> np.ndarray:
    """
    Load camera intrinsics from JSON file.
    
    Args:
        intrinsics_file: Path to camera_intrinsics.json
    
    Returns:
        K: (3, 3) camera intrinsic matrix
    """
    if os.path.exists(intrinsics_file):
        with open(intrinsics_file, 'r') as f:
            intrinsics = json.load(f)
        
        # Use saved K matrix if available
        if 'K' in intrinsics:
            return np.array(intrinsics['K'], dtype=np.float64)
        
        # Otherwise build from components
        fx = intrinsics.get('fx', intrinsics.get('focal_length', 3648.0))
        fy = intrinsics.get('fy', fx)
        cx = intrinsics.get('cx', intrinsics.get('image_width', 5472) / 2.0)
        cy = intrinsics.get('cy', intrinsics.get('image_height', 3648) / 2.0)
        
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        return K
    
    # Fallback: default DJI Zenmuse L1 parameters
    print(f"Warning: Camera intrinsics file not found. Using defaults.")
    return np.array([
        [3648.0, 0, 2736.0],
        [0, 3648.0, 1824.0],
        [0, 0, 1]
    ], dtype=np.float64)


def build_global_poses(
    G: nx.Graph,
    relative_poses: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, Dict]:
    """
    Build global poses by BFS on MST using world-to-camera composition.

    We store:
      R_wc: world -> camera rotation
      t_wc: world -> camera translation
    Then camera center: C = -R_wc^T @ t_wc
    """
    root = max(G.nodes(), key=lambda n: G.degree(n))

    poses = {
        root: {
            "R_wc": np.eye(3, dtype=np.float64),
            "t_wc": np.zeros(3, dtype=np.float64),
        }
    }

    visited = {root}
    queue = [root]

    while queue:
        parent = queue.pop(0)
        R_wc_p = poses[parent]["R_wc"]
        t_wc_p = poses[parent]["t_wc"]

        for child in G.neighbors(parent):
            if child in visited:
                continue

            # Need relative transform parent->child (R_pc, t_pc)
            if (parent, child) in relative_poses:
                R_pc, t_pc = relative_poses[(parent, child)]
            elif (child, parent) in relative_poses:
                # invert child->parent to get parent->child
                R_cp, t_cp = relative_poses[(child, parent)]
                R_pc = R_cp.T
                t_pc = (-R_cp.T @ t_cp).reshape(3)
            else:
                continue

            if R_pc is None or t_pc is None:
                continue

            R_pc = np.asarray(R_pc, dtype=np.float64)
            t_pc = np.asarray(t_pc, dtype=np.float64).reshape(3)  # unit scale

            # Compose: (world->child) = (parent->child) ∘ (world->parent)
            R_wc_c = R_pc @ R_wc_p
            t_wc_c = R_pc @ t_wc_p + t_pc

            poses[child] = {"R_wc": R_wc_c, "t_wc": t_wc_c}
            visited.add(child)
            queue.append(child)

    # Convert to your old format: store camera-to-world R and camera center C
    global_poses = {}
    for img, p in poses.items():
        R_wc = p["R_wc"]
        t_wc = p["t_wc"].reshape(3, 1)
        C = (-R_wc.T @ t_wc).ravel()
        R_cw = R_wc.T
        global_poses[img] = {"R": R_cw, "C": C}

    return global_poses


def umeyama_similarity(X: np.ndarray, Y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Umeyama similarity transform mapping X -> Y:
        Y ≈ s * R @ X + t
    X, Y: (N, 3)
    Returns: s (scalar), R (3,3), t (3,)
    """
    assert X.shape == Y.shape and X.shape[1] == 3
    n = X.shape[0]

    muX = X.mean(axis=0)
    muY = Y.mean(axis=0)

    Xc = X - muX
    Yc = Y - muY

    # covariance (mapping X->Y)
    Sigma = (Yc.T @ Xc) / n  # (3,3)

    U, D, Vt = np.linalg.svd(Sigma)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vt  # proper rotation

    varX = (Xc ** 2).sum() / n
    s = float(np.trace(np.diag(D) @ S) / (varX + 1e-12))

    t = muY - s * (R @ muX)
    return s, R, t


def align_to_gps(estimated_poses: Dict[str, Dict],
                 gps_positions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Align estimated camera centers to GPS using Umeyama similarity transform.
    Returns aligned centers in GPS frame.
    """
    common = [img for img in estimated_poses.keys() if img in gps_positions]
    if len(common) < 3:
        return {img: np.asarray(estimated_poses[img]['C']).ravel()[:3] for img in estimated_poses.keys()}

    X_est = []
    Y_gps = []
    for img in common:
        c_est = np.asarray(estimated_poses[img]['C']).ravel()[:3]
        c_gps = np.asarray(gps_positions[img]).ravel()[:3]
        if c_est.shape == (3,) and c_gps.shape == (3,):
            X_est.append(c_est)
            Y_gps.append(c_gps)

    if len(X_est) < 3:
        return {img: np.asarray(estimated_poses[img]['C']).ravel()[:3] for img in estimated_poses.keys()}

    X_est = np.asarray(X_est, dtype=np.float64)
    Y_gps = np.asarray(Y_gps, dtype=np.float64)

    s, R, t = umeyama_similarity(X_est, Y_gps)

    # Debug prints (these should make sense now)
    import sys
    print(f"[ALIGN] N={len(X_est)}", file=sys.stderr)
    print(f"[ALIGN] scale s={s:.6f}", file=sys.stderr)
    print(f"[ALIGN] det(R)={np.linalg.det(R):.6f}", file=sys.stderr)
    print(f"[ALIGN] t={t}", file=sys.stderr)

    aligned = {}
    for img, pose in estimated_poses.items():
        c = np.asarray(pose['C']).ravel()[:3].astype(np.float64)
        aligned[img] = s * (R @ c) + t
    return aligned


def compute_relative_rotation_from_metadata(
    metadata: Dict,
    img1: str,
    img2: str
) -> Optional[np.ndarray]:
    """
    Compute relative rotation between two images from metadata gimbal angles.
    
    Returns:
        R_meta_ij: (3, 3) relative rotation matrix or None
    """
    def get_rotation_from_metadata(img_name: str) -> Optional[np.ndarray]:
        """Get camera rotation from gimbal angles in metadata."""
        img_data = metadata.get(img_name, {})
        
        # Try gimbal angles first (camera orientation), then flight angles
        yaw = img_data.get('GimbalYawDegree', img_data.get('FlightYawDegree', None))
        pitch = img_data.get('GimbalPitchDegree', img_data.get('FlightPitchDegree', None))
        roll = img_data.get('GimbalRollDegree', img_data.get('FlightRollDegree', None))
        
        if yaw is not None and pitch is not None and roll is not None:
            # DJI convention: typically ZYX Euler (yaw about Z, pitch about Y, roll about X)
            # Camera frame: Z forward, Y down, X right (or similar)
            # Using 'ZYX' order with degrees
            R = Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()
            return R
        return None
    
    R1 = get_rotation_from_metadata(img1)
    R2 = get_rotation_from_metadata(img2)
    
    if R1 is None or R2 is None:
        return None
    
    # Relative rotation: R_ij = R_j @ R_i^T
    R_ij = R2 @ R1.T
    return R_ij


def compute_pose_errors(
    estimated_poses: Dict[str, Dict],
    aligned_centers: Dict[str, np.ndarray],
    gps_positions: Dict[str, np.ndarray],
    metadata: Dict,
    G: nx.Graph,
    relative_poses: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]
) -> Dict:
    """
    Compute rotation and translation errors compared to metadata.
    
    FIXED: Use relative rotation errors (between image pairs) instead of absolute.
    
    Note: Due to ambiguity in DJI gimbal frame conventions, pose evaluation is 
    performed using relative rotation errors between image pairs rather than 
    absolute orientation comparison. This avoids coordinate frame ambiguities 
    and provides more meaningful evaluation metrics.
    
    Returns:
        Dictionary with error statistics
    """
    errors = {
        'relative_rotation_errors': [],
        'translation_errors_xy': [],
        'translation_errors_z': [],
        'translation_errors_3d': []
    }
    
    # Translation errors (after GPS alignment) - only for aligned images
    for img in estimated_poses.keys():
        if img not in gps_positions:
            continue
        if img not in aligned_centers:
            continue
        
        C_aligned = aligned_centers[img]
        C_gps = gps_positions[img]
        
        error_xy = np.linalg.norm(C_aligned[:2] - C_gps[:2])
        error_z = abs(C_aligned[2] - C_gps[2])
        error_3d = np.linalg.norm(C_aligned - C_gps)
        
        errors['translation_errors_xy'].append(error_xy)
        errors['translation_errors_z'].append(error_z)
        errors['translation_errors_3d'].append(error_3d)
    
    # Relative rotation errors (for edges that succeeded)
    for (img1, img2), (R_est_rel, _) in relative_poses.items():
        # Get estimated relative rotation from global poses
        if img1 in estimated_poses and img2 in estimated_poses:
            R_est_1 = estimated_poses[img1]['R']
            R_est_2 = estimated_poses[img2]['R']
            R_est_ij = R_est_2 @ R_est_1.T
            
            # Get metadata relative rotation
            R_meta_ij = compute_relative_rotation_from_metadata(metadata, img1, img2)
            
            if R_meta_ij is not None:
                # Compute rotation error
                R_err = R_est_ij @ R_meta_ij.T
                trace = np.trace(R_err)
                angle_rad = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                angle_deg = np.rad2deg(angle_rad)
                errors['relative_rotation_errors'].append(angle_deg)
    
    # Compute statistics
    stats = {}
    for key, values in errors.items():
        if len(values) > 0:
            stats[key] = {
                'mean': np.mean(values),
                'median': np.median(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values)
            }
    
    return stats


def process_edge(
    img1: str,
    img2: str,
    features_dir: Path,
    K: np.ndarray,
    ratio_thresh: float,
    ransac_thresh: float,
    min_inliers: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int, str]:
    """
    Process a single edge: match features, estimate pose.
    
    Returns:
        R: Rotation matrix or None
        t: Translation vector or None
        num_matches: Number of matches
        num_inliers: Number of inliers after pose recovery
        status: 'success', 'insufficient_matches', 'essential_failed', 'pose_recovery_failed', 'error'
    """
    try:
        # Load features
        kpts1, desc1, scores1 = load_features(features_dir, img1)
        kpts2, desc2, scores2 = load_features(features_dir, img2)
        
        # Match features (with mutual check)
        matches = match_features(desc1, desc2, ratio_thresh=ratio_thresh, mutual_check=True)
        
        if len(matches) < min_inliers:
            return None, None, len(matches), 0, 'insufficient_matches'
        
        # Estimate Essential matrix
        E, inlier_mask, num_inliers = estimate_essential_matrix(
            kpts1, kpts2, matches, K,
            ransac_thresh=ransac_thresh,
            min_inliers=min_inliers
        )
        
        if E is None:
            return None, None, len(matches), 0, 'essential_failed'
        
        # Recover pose
        R, t, num_inliers_pose = recover_pose(E, kpts1, kpts2, matches, inlier_mask, K)
        
        if R is None:
            return None, None, len(matches), num_inliers, 'pose_recovery_failed'
        
        return R, t, len(matches), num_inliers_pose, 'success'
        
    except Exception as e:
        return None, None, 0, 0, f'error: {str(e)}'


def load_gps_positions(metadata: Dict, utm_zone: Optional[int] = None) -> Dict[str, np.ndarray]:
    """
    Load GPS positions and convert to UTM meters.
    
    Returns:
        Dictionary mapping image_name -> (x, y, z) in UTM meters
    """
    from pyproj import Transformer
    
    gps_positions = {}
    
    # Determine UTM zone from first image
    first_img = list(metadata.keys())[0]
    first_data = metadata[first_img]
    lon = first_data.get('GPSLongitude', first_data.get('Composite:GPSLongitude', 0))
    
    if utm_zone is None:
        utm_zone = int((lon + 180) / 6) + 1
    
    lat = first_data.get('GPSLatitude', first_data.get('Composite:GPSLatitude', 0))
    hemisphere = 'north' if lat >= 0 else 'south'
    utm_crs = f'EPSG:{"326" if hemisphere == "north" else "327"}{utm_zone:02d}'
    
    transformer = Transformer.from_crs('EPSG:4326', utm_crs, always_xy=True)
    
    for img_name, img_data in metadata.items():
        lat = img_data.get('GPSLatitude', img_data.get('Composite:GPSLatitude', 0))
        lon = img_data.get('GPSLongitude', img_data.get('Composite:GPSLongitude', 0))
        rel_alt = float(str(img_data.get('RelativeAltitude', img_data.get('XMP:RelativeAltitude', 0))).replace('+', ''))
        
        if lat != 0 and lon != 0:
            x, y = transformer.transform(lon, lat)
            z = rel_alt
            gps_positions[img_name] = np.array([x, y, z])
    
    return gps_positions


def main():
    parser = argparse.ArgumentParser(description='Estimate camera poses from MST graph using RootSIFT features')
    parser.add_argument('--mst-graph', type=str, 
                       default='/cta/users/grad8/cv_project/mst_expansion_graph.gml',
                       help='Path to MST graph GML file')
    parser.add_argument('--features-dir', type=str,
                       default='/cta/users/grad8/cv_project/feature detection/features_output/siftoutput_rootsift',
                       help='Directory containing RootSIFT feature NPZ files')
    parser.add_argument('--metadata', type=str,
                       default='/cta/users/grad8/cv_project/images_metadata.json',
                       help='Path to images metadata JSON file')
    parser.add_argument('--camera-intrinsics', type=str,
                       default='/cta/users/grad8/cv_project/camera_intrinsics.json',
                       help='Path to camera intrinsics JSON file')
    parser.add_argument('--output-dir', type=str,
                       default='/cta/users/grad8/cv_project/pose_estimation',
                       help='Output directory for results')
    parser.add_argument('--ratio-thresh', type=float, default=0.75,
                       help='Lowe ratio threshold for feature matching')
    parser.add_argument('--ransac-thresh', type=float, default=1.5,
                       help='RANSAC threshold in pixels')
    parser.add_argument('--min-inliers', type=int, default=20,
                       help='Minimum number of inliers required')
    parser.add_argument('--reduced-tcn-graph', type=str, default=None,
                       help='Path to Reduced-TCN graph for backup edges (optional)')
    parser.add_argument('--enable-backup-edges', action='store_true',
                       help='Enable backup edge attempts for failed MST edges')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    start_time = time.time()
    
    print("="*60)
    print("Camera Pose Estimation from MST Graph (RootSIFT)")
    print("="*60)
    
    # Load MST graph
    print(f"\n1. Loading MST graph from {args.mst_graph}...")
    G = nx.read_gml(args.mst_graph)
    print(f"   Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Load metadata
    print(f"\n2. Loading metadata from {args.metadata}...")
    metadata = {}
    if os.path.exists(args.metadata):
        with open(args.metadata, 'r') as f:
            metadata = json.load(f)
        print(f"   Loaded metadata for {len(metadata)} images")
    else:
        print(f"   Warning: Metadata file not found. Using default camera parameters.")
        # Try alternative locations
        alt_paths = [
            '/cta/users/grad8/Drone-Footprints/images_metadata.json',
            '/cta/users/grad8/cv_project/input/images_metadata.json'
        ]
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                with open(alt_path, 'r') as f:
                    metadata = json.load(f)
                print(f"   Loaded metadata from alternative location: {alt_path}")
                print(f"   Loaded metadata for {len(metadata)} images")
                break
    
    # Load GPS positions
    print(f"\n3. Loading GPS positions...")
    gps_positions = load_gps_positions(metadata)
    print(f"   Loaded GPS positions for {len(gps_positions)} images")
    
    # Load camera intrinsics
    print(f"\n4. Loading camera intrinsics from {args.camera_intrinsics}...")
    K = load_camera_intrinsics(args.camera_intrinsics)
    print(f"   Camera intrinsic matrix K:")
    print(f"   {K}")
    
    # Load features directory
    features_dir = Path(args.features_dir)
    print(f"\n5. Features directory: {features_dir}")
    
    # Load Reduced-TCN graph for backup edges (if enabled)
    backup_graph = None
    if args.enable_backup_edges and args.reduced_tcn_graph:
        if os.path.exists(args.reduced_tcn_graph):
            print(f"\n5.5. Loading Reduced-TCN graph for backup edges...")
            backup_graph = nx.read_gml(args.reduced_tcn_graph)
            print(f"   Backup graph: {backup_graph.number_of_nodes()} nodes, {backup_graph.number_of_edges()} edges")
        else:
            print(f"   Warning: Reduced-TCN graph not found, backup edges disabled")
    
    # Process each MST edge
    print(f"\n6. Processing MST edges (matching + pose estimation)...")
    relative_poses = {}
    edge_results = []
    failed_edges = []  # Track failed edges for backup attempts
    
    edges = list(G.edges())
    edge_start_time = time.time()
    
    for img1, img2 in tqdm(edges, desc="Processing edges"):
        # Try primary edge with standard parameters
        R, t, num_matches, num_inliers, status = process_edge(
            img1, img2, features_dir, K,
            ratio_thresh=args.ratio_thresh,
            ransac_thresh=args.ransac_thresh,
            min_inliers=args.min_inliers
        )
        
        if status == 'success':
            relative_poses[(img1, img2)] = (R, t)
            edge_results.append({
                'image1': img1,
                'image2': img2,
                'num_matches': num_matches,
                'num_inliers': num_inliers,
                'status': 'success'
            })
        else:
            # Try with looser ratio threshold (retry)
            if status in ['insufficient_matches', 'essential_failed']:
                R_retry, t_retry, num_matches_retry, num_inliers_retry, status_retry = process_edge(
                    img1, img2, features_dir, K,
                    ratio_thresh=0.8,  # Looser threshold
                    ransac_thresh=args.ransac_thresh,
                    min_inliers=args.min_inliers
                )
                
                if status_retry == 'success':
                    relative_poses[(img1, img2)] = (R_retry, t_retry)
                    edge_results.append({
                        'image1': img1,
                        'image2': img2,
                        'num_matches': num_matches_retry,
                        'num_inliers': num_inliers_retry,
                        'status': 'success_retry'
                    })
                    continue
            
            # Store failed edge for potential backup
            failed_edges.append((img1, img2, status))
            edge_results.append({
                'image1': img1,
                'image2': img2,
                'num_matches': num_matches,
                'num_inliers': num_inliers,
                'status': status
            })
    
    # Try backup edges for failed MST edges (if enabled)
    if args.enable_backup_edges and backup_graph is not None and len(failed_edges) > 0:
        print(f"\n6.5. Attempting backup edges for {len(failed_edges)} failed MST edges...")
        backup_successes = 0
        
        for img1, img2, original_status in tqdm(failed_edges[:50], desc="Backup edges"):  # Limit to 50 to avoid too long runtime
            # Get neighbors from Reduced-TCN graph
            if img1 in backup_graph and img2 in backup_graph:
                # Try neighbors of img1 that are not in MST
                neighbors = list(backup_graph.neighbors(img1))
                for neighbor in neighbors:
                    if neighbor != img2 and (img1, neighbor) not in relative_poses and (neighbor, img1) not in relative_poses:
                        R_backup, t_backup, num_matches_backup, num_inliers_backup, status_backup = process_edge(
                            img1, neighbor, features_dir, K,
                            ratio_thresh=0.8,
                            ransac_thresh=args.ransac_thresh,
                            min_inliers=args.min_inliers
                        )
                        
                        if status_backup == 'success':
                            relative_poses[(img1, neighbor)] = (R_backup, t_backup)
                            backup_successes += 1
                            break  # Only add one backup edge per failed edge
        
        if backup_successes > 0:
            print(f"   Added {backup_successes} backup edges")
    
    # Save edge results
    edge_results_file = output_dir / 'edge_results.csv'
    with open(edge_results_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image1', 'image2', 'num_matches', 'num_inliers', 'status'])
        writer.writeheader()
        writer.writerows(edge_results)
    print(f"\n   Saved edge results to {edge_results_file}")
    
    edge_time = time.time() - edge_start_time
    
    successful_edges = sum(1 for r in edge_results if r['status'] in ('success', 'success_retry'))
    print(f"   Successful edges: {successful_edges}/{len(edges)} ({100*successful_edges/len(edges):.1f}%)")
    print(f"   Edge processing time: {edge_time:.2f} seconds")
    
    # Build global poses
    print(f"\n7. Building global camera poses...")
    global_poses = build_global_poses(G, relative_poses)
    print(f"   Reconstructed poses for {len(global_poses)} images (unit scale)")
    
    # Align to GPS
    print(f"\n8. Aligning to GPS positions...")
    aligned_centers = align_to_gps(global_poses, gps_positions)
    print(f"   Aligned {len(aligned_centers)} camera centers")
    
    # Compute errors
    print(f"\n9. Computing pose errors...")
    error_stats = compute_pose_errors(global_poses, aligned_centers, gps_positions, metadata, G, relative_poses)
    
    # Save results
    print(f"\n10. Saving results...")
    
    # Save global poses
    poses_file = output_dir / 'global_poses.csv'
    with open(poses_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'cx', 'cy', 'cz', 'r11', 'r12', 'r13', 'r21', 'r22', 'r23', 'r31', 'r32', 'r33'])
        for img, pose in global_poses.items():
            R = pose['R']
            C = pose['C']
            writer.writerow([img, C[0], C[1], C[2], 
                           R[0,0], R[0,1], R[0,2],
                           R[1,0], R[1,1], R[1,2],
                           R[2,0], R[2,1], R[2,2]])
    print(f"   Saved global poses to {poses_file}")
    
    # Save aligned poses
    aligned_file = output_dir / 'aligned_poses.csv'
    with open(aligned_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'cx', 'cy', 'cz'])
        for img, C in aligned_centers.items():
            writer.writerow([img, C[0], C[1], C[2]])
    print(f"   Saved aligned poses to {aligned_file}")
    
    # Save error statistics
    error_file = output_dir / 'error_statistics.json'
    with open(error_file, 'w') as f:
        json.dump(error_stats, f, indent=2)
    print(f"   Saved error statistics to {error_file}")
    
    total_time = time.time() - start_time
    
    # Print summary
    print(f"\n{'='*60}")
    print("Pose Estimation Summary (RootSIFT)")
    print(f"{'='*60}")
    print(f"Total edges processed: {len(edges)}")
    print(f"Successful edges: {successful_edges} ({100*successful_edges/len(edges):.1f}%)")
    print(f"Images with poses: {len(global_poses)}/{G.number_of_nodes()}")
    print(f"\nTotal processing time: {total_time:.2f} seconds")
    print(f"Edge processing time: {edge_time:.2f} seconds")
    print(f"Average time per edge: {edge_time/len(edges):.4f} seconds")
    
    if error_stats:
        print(f"\nError Statistics:")
        if 'relative_rotation_errors' in error_stats:
            rot = error_stats['relative_rotation_errors']
            print(f"  Relative Rotation Error (degrees):")
            print(f"    Mean: {rot['mean']:.2f}, Median: {rot['median']:.2f}, Std: {rot['std']:.2f}")
            print(f"    Count: {rot['count']} edges")
        
        if 'translation_errors_3d' in error_stats:
            trans = error_stats['translation_errors_3d']
            print(f"  Translation Error 3D (meters):")
            print(f"    Mean: {trans['mean']:.2f}, Median: {trans['median']:.2f}, Std: {trans['std']:.2f}")
            print(f"    Count: {trans['count']} images")
        
        if 'translation_errors_xy' in error_stats:
            trans_xy = error_stats['translation_errors_xy']
            print(f"  Translation Error XY (meters):")
            print(f"    Mean: {trans_xy['mean']:.2f}, Median: {trans_xy['median']:.2f}, Std: {trans_xy['std']:.2f}")
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")
    
    # Save timing information
    timing_file = output_dir / 'timing.json'
    with open(timing_file, 'w') as f:
        json.dump({
            'total_time': total_time,
            'edge_processing_time': edge_time,
            'average_time_per_edge': edge_time / len(edges),
            'num_edges': len(edges),
            'num_successful_edges': successful_edges
        }, f, indent=2)
    print(f"   Saved timing information to {timing_file}")


if __name__ == '__main__':
    main()

