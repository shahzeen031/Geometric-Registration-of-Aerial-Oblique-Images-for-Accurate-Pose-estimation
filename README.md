# Geometric Registration of Aerial Oblique Images for Accurate Pose Estimation

## Project Overview

This project implements a complete pipeline for geometric registration and pose estimation of aerial oblique images captured by UAV/drone systems. The pipeline processes drone imagery to estimate accurate camera poses using computer vision techniques, graph-based connection networks, and epipolar geometry.

### Key Achievements

- ✅ **452/774 edges successfully processed (58.4%)** using RootSIFT features
- ✅ **Mean rotation error: 1.16°** (excellent accuracy)
- ✅ **Mean translation error: 30.39m (3D), 0.35m (Z)** (good accuracy)
- ✅ **60 images with reconstructed poses** from 364 total images
- ✅ **Comprehensive comparison** of RootSIFT vs SuperPoint feature detectors

---

## Pipeline Architecture

The complete pipeline consists of five major stages:

### Stage 1: Footprint Overlap Detection
**Goal**: Identify overlapping image pairs using spatial analysis

- **Algorithm**: KNN-based overlap detection with SDC (Spatial Distribution Constraint) termination
- **Input**: GeoTIFF footprint files (4 corner coordinates per image)
- **Output**: Initial overlapping pairs (`overlapping_pairs.csv`)
- **Script**: `footprint_overlap_knn.py`
- **Documentation**: `KNN_FOOTPRINT_OVERLAP_ALGORITHM.md`

**Key Features**:
- Four-quadrant indicator for early termination
- Non-intersection streak counter
- Efficient spatial indexing with ball-tree

### Stage 2: Spatial Overlap Filtering
**Goal**: Remove pairs with too narrow or too small overlaps

- **Algorithm**: Spatial Overlap Constraint (SOC) filtering
- **Criteria**: `Wo/Wt >= WR` and `Ho/Ht >= HR` (overlap width/height ratios)
- **Script**: `filter_overlap_pairs.py`
- **Documentation**: `SPATIAL_OVERLAP_FILTERING.md`

### Stage 3: Graph Construction
**Goal**: Build connection networks representing image relationships

#### 3.1 Full-TCN Graph
- All intersected match pairs (before SOC filtering)
- **Script**: `build_full_tcn_graph.py`
- **Output**: `full_tcn_graph.gml`

#### 3.2 Reduced-TCN Graph
- Match pairs after SOC filtering
- Weighted edges based on overlap area and intersection angle
- **Script**: `build_reduced_tcn_graph.py`
- **Output**: `reduced_tcn_graph.gml`
- **Documentation**: `REDUCED_TCN_GRAPH_CONSTRUCTION.md`

#### 3.3 MST-Expansion Graph
- Enhanced Minimum Spanning Tree with orthogonal connections
- Expands critical connections in direction orthogonal to spanning direction
- **Script**: `mst_expansion.py`
- **Output**: `mst_expansion_graph.gml`
- **Documentation**: `MST_EXPANSION_ALGORITHM.md`

**Summary**: `GRAPH_CONSTRUCTION_SUMMARY.md`

### Stage 4: Feature Detection
**Goal**: Extract robust features from images

#### 4.1 SIFT Features
- **Detector**: OpenCV SIFT
- **Output**: `keypoints_xy`, `descriptors`, `scores`, `scales`, `angles`
- **Script**: `feature detection/detect_sift_features.py`
- **Output Directory**: `feature detection/features_output/siftoutput/`

#### 4.2 SIFT Feature Pruning
- Select top-K features (default: 8000) based on scores
- **Script**: `feature detection/reduce_sift_features.py`

#### 4.3 RootSIFT Normalization
- Apply RootSIFT normalization (L1 → sqrt → L2)
- Improves matching robustness
- **Script**: `feature detection/apply_rootsift.py`
- **Output Directory**: `feature detection/features_output/siftoutput_rootsift/`

#### 4.4 SuperPoint Features
- **Detector**: Deep learning-based SuperPoint (PyTorch)
- **Output**: `keypoints_xy`, `descriptors`, `scores`
- **Script**: `feature detection/detect_superpoint_features.py`
- **Output Directory**: `feature detection/features_output/superpointoutput/`

**Evaluation**: `feature detection/FEATURE_DETECTION_EVALUATION.md`

### Stage 5: Pose Estimation
**Goal**: Estimate camera poses from feature matches

#### 5.1 RootSIFT-Based Pose Estimation
- **Script**: `estimate_poses_from_mst.py`
- **Features**: RootSIFT (128-dim descriptors)
- **Pipeline**:
  1. Feature matching (KNN + Lowe ratio + mutual check)
  2. Essential matrix estimation (RANSAC)
  3. Pose recovery (relative R, t)
  4. Global pose chaining (world-to-camera representation)
  5. GPS alignment (Umeyama similarity transform)
  6. Error evaluation (relative rotation, translation errors)
- **Output**: `pose_estimation/`
- **Results**: `POSE_ESTIMATION_FINAL_RESULTS.md`

#### 5.2 SuperPoint-Based Pose Estimation
- **Script**: `estimate_poses_from_mst_superpoint.py`
- **Features**: SuperPoint (256-dim descriptors)
- **Output**: `pose_estimation_superpoint/`

#### 5.3 Comparison
- **Script**: `compare_rootsift_superpoint.py`
- **Output**: `pose_estimation_comparison/`
- **Report**: `pose_estimation_comparison/COMPARISON_REPORT.md`

---


## Quick Start

### Prerequisites

```bash
pip install numpy opencv-python networkx scipy scikit-learn shapely pyproj tqdm matplotlib torch torchvision kornia
```

### Running the Complete Pipeline

#### Step 1: Detect Overlapping Footprints
```bash
python footprint_overlap_knn.py \
    --geotiff-dir footprints/geotiffs \
    --output overlapping_pairs.csv \
    --k 50 \
    --ti 10
```

#### Step 2: Filter Overlaps (Spatial Overlap Constraint)
```bash
python filter_overlap_pairs.py \
    --input overlapping_pairs.csv \
    --geotiff-dir footprints/geotiffs \
    --output filtered_pairs.csv \
    --wr 0.3 \
    --hr 0.3
```

#### Step 3: Build Connection Networks
```bash
# Full-TCN
python build_full_tcn_graph.py \
    --input overlapping_pairs.csv \
    --output full_tcn_graph.gml

# Reduced-TCN
python build_reduced_tcn_graph.py \
    --output reduced_tcn_graph.gml

# MST-Expansion
python mst_expansion.py \
    --input reduced_tcn_graph.gml \
    --output mst_expansion_graph.gml \
    --alpha 45 \
    --te 1 \
    --re 1.2
```

#### Step 4: Detect Features
```bash
# SIFT + RootSIFT
python "feature detection/detect_sift_features.py"
python "feature detection/reduce_sift_features.py" --top-k 8000
python "feature detection/apply_rootsift.py"

# SuperPoint (optional)
python "feature detection/detect_superpoint_features.py"
```

#### Step 5: Estimate Poses
```bash
# RootSIFT
python estimate_poses_from_mst.py \
    --mst-graph mst_expansion_graph.gml \
    --features-dir "feature detection/features_output/siftoutput_rootsift" \
    --min-inliers 20

# SuperPoint (optional)
python estimate_poses_from_mst_superpoint.py \
    --min-inliers 20

# Compare both methods
python compare_rootsift_superpoint.py
```

---

## Results Summary

### Graph Construction Results

| Graph Type | Nodes | Edges | Description |
|------------|-------|-------|-------------|
| Full-TCN | 364 | 9,588 | All intersected pairs |
| Reduced-TCN | 364 | 8,732 | After SOC filtering |
| MST-Expansion | 364 | 774 | Enhanced MST |

### Pose Estimation Results (RootSIFT)

- **Success Rate**: 452/774 edges (58.4%)
- **Images with Poses**: 60/364 (16.5%)
- **Processing Time**: 410.07 seconds total, 0.53s per edge
- **Rotation Accuracy**: 1.16° mean, 0.68° median
- **Translation Accuracy**: 
  - XY: 30.38m mean, 26.01m median
  - Z: 0.35m mean, 0.30m median (excellent!)
  - 3D: 30.39m mean, 26.01m median

### RootSIFT vs SuperPoint Comparison

| Metric | RootSIFT | SuperPoint | Winner |
|--------|----------|------------|--------|
| **Success Rate** | 58.4% | 59.8% | SuperPoint (+1.4%) |
| **Processing Time** | 410s | 446s | RootSIFT (1.09x faster) |
| **Rotation Error** | 1.16° | 1.23° | RootSIFT (similar) |
| **Translation XY** | 30.38m | 36.84m | RootSIFT (21% better) |
| **Translation Z** | 0.35m | 1.71m | RootSIFT (79% better) |
| **Translation 3D** | 30.39m | 36.95m | RootSIFT (18% better) |

**Recommendation**: RootSIFT is preferred for superior translation accuracy, especially in altitude estimation.

---

## Key Algorithms

### 1. KNN Overlap Detection with SDC Termination
- Spatial indexing with ball-tree (haversine metric)
- Four-quadrant indicator for early termination
- Non-intersection streak counter
- **Reference**: `KNN_FOOTPRINT_OVERLAP_ALGORITHM.md`

### 2. Spatial Overlap Constraint (SOC) Filtering
- Filters pairs with `Wo/Wt < WR` or `Ho/Ht < HR`
- Removes narrow or small overlaps
- **Reference**: `SPATIAL_OVERLAP_FILTERING.md`

### 3. Reduced-TCN Graph Construction
- Weighted edges: `w = Rw * w_area + (1-Rw) * w_angle`
- Direction vectors from projection centers to footprint centroids
- Intersection angles between image pairs
- **Reference**: `REDUCED_TCN_GRAPH_CONSTRUCTION.md`

### 4. MST-Expansion Algorithm
- PCA-based expansion direction detection
- Wedge region search for orthogonal connections
- Eigenvalue ratio check for isotropy
- **Reference**: `MST_EXPANSION_ALGORITHM.md`

### 5. Pose Estimation Pipeline
- Feature matching: KNN + Lowe ratio + mutual check
- Essential matrix: RANSAC with pixel coordinates + K
- Pose recovery: `cv2.recoverPose` with proper normalization
- Global chaining: World-to-camera representation
- GPS alignment: Umeyama similarity transform (SVD-based)
- **Reference**: `POSE_ESTIMATION_PIPELINE.md`

---

## Technical Highlights

### Critical Fixes Applied

1. **Umeyama Alignment**: Proper SVD-based similarity transform (fixed 2.5M → 30.39m translation errors)
2. **Pose Chaining**: World-to-camera representation for consistent propagation
3. **Inlier Counting**: Fixed to use `recoverPose` inliers correctly
4. **Epipolar Geometry**: Direct use of pixel coordinates with K matrix
5. **Relative Rotation Evaluation**: Frame-independent error metrics

### Key Innovations

- **SDC Termination**: Early stopping in overlap detection reduces computation
- **SOC Filtering**: Removes geometrically invalid pairs before matching
- **MST-Expansion**: Enhances connection network with orthogonal edges
- **RootSIFT Normalization**: Improves feature matching robustness
- **World-to-Camera Chaining**: Eliminates sign ambiguities in pose propagation



---

## Dataset Information

- **Total Images**: 364
- **Image Format**: DJI Zenmuse L1 mission images
- **Image Size**: 5472 × 3648 pixels
- **Coordinate System**: UTM (meters)
- **Altitude Reference**: Relative altitude (w.r.t. takeoff)
- **Camera**: DJI Zenmuse L1
- **Focal Length**: 3648 pixels (estimated from EXIF)

---

## Performance Metrics

### Processing Speed
- **Overlap Detection**: ~2-3 minutes for 364 images
- **Graph Construction**: ~1-2 minutes
- **Feature Detection**: 
  - SIFT: ~30-60 seconds per image
  - SuperPoint: ~5-10 seconds per image (GPU)
- **Pose Estimation**: 
  - RootSIFT: 0.53s per edge (410s total for 774 edges)
  - SuperPoint: 0.58s per edge (446s total for 774 edges)

### Accuracy Metrics
- **Rotation**: 1.16° mean error (excellent)
- **Translation XY**: 30.38m mean error (reasonable for unit-scale estimation)
- **Translation Z**: 0.35m mean error (excellent relative altitude accuracy)

---

## Future Improvements

1. **Bundle Adjustment**: Refine poses using all successful edges (expected: <5m translation error)
2. **Pose Graph Optimization**: Rotation averaging for improved global consistency
3. **Scale Optimization**: Joint optimization of all edge scales
4. **Backup Edge Expansion**: Increase pose coverage beyond 60/364 images
5. **Visualization**: Trajectory plots and error heatmaps

---

## Citation

If you use this code in your research, please cite:

```
Geometric Registration of Aerial Oblique Images for Accurate Pose Estimation
```

---

## License

[Specify your license here]

---

## Contact

[Your contact information]

---

## Acknowledgments

This project implements algorithms for geometric registration and pose estimation of aerial oblique images, with a focus on:
- Efficient overlap detection using spatial indexing
- Graph-based connection network construction
- Robust feature detection and matching
- Accurate pose estimation using epipolar geometry
- Comprehensive evaluation and comparison of feature detectors

