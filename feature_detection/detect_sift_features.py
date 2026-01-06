#!/usr/bin/env python3
"""
SIFT Feature Detection Script
Detects SIFT features on all images in the input directory and saves results as NPZ files.
"""

import cv2
import numpy as np
import os
from pathlib import Path
import argparse
from tqdm import tqdm


def detect_sift_features(image_path, sift=None):
    """
    Detect SIFT features in an image.
    
    Args:
        image_path: Path to the image file
        sift: cv2.SIFT detector (if None, creates a new one)
    
    Returns:
        keypoints_xy: (N, 2) array of keypoint coordinates
        descriptors: (N, 128) array of SIFT descriptors
        scores: (N,) array of keypoint response scores
        scales: (N,) array of keypoint scales
        angles: (N,) array of keypoint angles (in degrees)
    """
    if sift is None:
        sift = cv2.SIFT_create()
    
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Detect keypoints and compute descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    if len(keypoints) == 0:
        # Return empty arrays with correct shapes
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 128), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )
    
    # Extract keypoint data
    N = len(keypoints)
    keypoints_xy = np.zeros((N, 2), dtype=np.float32)
    scores = np.zeros(N, dtype=np.float32)
    scales = np.zeros(N, dtype=np.float32)
    angles = np.zeros(N, dtype=np.float32)
    
    for i, kp in enumerate(keypoints):
        keypoints_xy[i, 0] = kp.pt[0]  # x coordinate
        keypoints_xy[i, 1] = kp.pt[1]  # y coordinate
        scores[i] = kp.response
        scales[i] = kp.size
        angles[i] = kp.angle
    
    # Ensure descriptors is a numpy array
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    else:
        descriptors = descriptors.astype(np.float32)
    
    return keypoints_xy, descriptors, scores, scales, angles


def process_images(input_dir, output_dir, image_extensions=None):
    """
    Process all images in input directory and save SIFT features.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save NPZ files
        image_extensions: List of image file extensions to process
    """
    if image_extensions is None:
        image_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG', '.tif', '.TIF']
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all image files
    input_path = Path(input_dir)
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f'*{ext}'))
        # Also check in subdirectories
        image_files.extend(input_path.rglob(f'*{ext}'))
    
    # Remove duplicates (in case of case-insensitive matches)
    image_files = list(set(image_files))
    
    if len(image_files) == 0:
        print(f"WARNING: No image files found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} image files to process")
    
    # Initialize SIFT detector
    sift = cv2.SIFT_create()
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            # Detect features
            keypoints_xy, descriptors, scores, scales, angles = detect_sift_features(image_path, sift)
            
            # Create output filename (same name as input, but with .npz extension)
            image_name = image_path.stem  # filename without extension
            output_path = Path(output_dir) / f"{image_name}.npz"
            
            # Save as NPZ file
            np.savez_compressed(
                str(output_path),
                keypoints_xy=keypoints_xy,
                descriptors=descriptors,
                scores=scores,
                scales=scales,
                angles=angles
            )
            
            successful += 1
            
        except Exception as e:
            print(f"\nERROR processing {image_path}: {e}")
            failed += 1
            continue
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(image_files)}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description='Detect SIFT features on images and save as NPZ files'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='/cta/users/grad8/cv_project/input',
        help='Input directory containing images (default: /cta/users/grad8/cv_project/input)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/cta/users/grad8/cv_project/feature detection/features_output/siftoutput',
        help='Output directory for NPZ files (default: feature detection/features_output/siftoutput)'
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.input):
        print(f"ERROR: Input directory does not exist: {args.input}")
        return
    
    print(f"Input directory: {args.input}")
    print(f"Output directory: {args.output}")
    print()
    
    # Process images
    process_images(args.input, args.output)


if __name__ == '__main__':
    main()

