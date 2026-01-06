#!/usr/bin/env python3
"""
Apply RootSIFT Normalization Script
Applies RootSIFT normalization to SIFT descriptors and saves the processed features.
"""

import numpy as np
import os
from pathlib import Path
import argparse
from tqdm import tqdm


def rootsift(descriptors, eps=1e-7):
    """
    Apply RootSIFT normalization to descriptors.
    
    RootSIFT improves matching robustness by:
    1. L1 normalization
    2. Square root
    3. L2 normalization (optional but recommended)
    
    Args:
        descriptors: (N, 128) array of SIFT descriptors
        eps: Small epsilon to avoid division by zero
    
    Returns:
        RootSIFT normalized descriptors: (N, 128)
    """
    if len(descriptors) == 0:
        return descriptors
    
    # L1 normalize
    desc = descriptors / (np.sum(descriptors, axis=1, keepdims=True) + eps)
    
    # Apply square root
    desc = np.sqrt(desc)
    
    # L2 normalize (optional but recommended)
    desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + eps)
    
    return desc.astype(np.float32)


def process_sift_files(input_dir, output_dir, apply_rootsift=True):
    """
    Process all SIFT NPZ files and apply RootSIFT normalization.
    
    Args:
        input_dir: Directory containing input SIFT NPZ files
        output_dir: Directory to save RootSIFT-processed NPZ files
        apply_rootsift: Whether to apply RootSIFT normalization
    """
    input_path = Path(input_dir)
    sift_files = sorted(list(input_path.glob('*.npz')))
    
    if len(sift_files) == 0:
        print(f"WARNING: No NPZ files found in {input_dir}")
        return
    
    print(f"Found {len(sift_files)} SIFT feature files to process")
    if apply_rootsift:
        print("Applying RootSIFT normalization...")
    else:
        print("Copying files without RootSIFT (for comparison)...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each file
    successful = 0
    failed = 0
    
    for npz_file in tqdm(sift_files, desc="Processing files"):
        try:
            # Load existing features
            data = np.load(npz_file)
            
            keypoints_xy = data['keypoints_xy']
            descriptors = data['descriptors']
            scores = data['scores']
            
            # Apply RootSIFT normalization
            if apply_rootsift:
                rootsift_descriptors = rootsift(descriptors)
            else:
                rootsift_descriptors = descriptors
            
            # Save minimal format: only keypoints_xy, descriptors, scores
            output_file = output_path / npz_file.name
            np.savez_compressed(
                str(output_file),
                keypoints_xy=keypoints_xy.astype(np.float32),
                descriptors=rootsift_descriptors.astype(np.float32),
                scores=scores.astype(np.float32)
            )
            
            successful += 1
            
        except Exception as e:
            print(f"\nERROR processing {npz_file}: {e}")
            failed += 1
            continue
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(sift_files)}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description='Apply RootSIFT normalization to SIFT features'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='/cta/users/grad8/cv_project/feature detection/features_output/siftoutput',
        help='Input directory containing SIFT NPZ files'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/cta/users/grad8/cv_project/feature detection/features_output/siftoutput_rootsift',
        help='Output directory for RootSIFT-processed NPZ files'
    )
    parser.add_argument(
        '--no-rootsift',
        action='store_true',
        help='Skip RootSIFT normalization (just copy files)'
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.input):
        print(f"ERROR: Input directory does not exist: {args.input}")
        return
    
    print(f"Input directory: {args.input}")
    print(f"Output directory: {args.output}")
    print()
    
    # Process files
    process_sift_files(
        args.input,
        args.output,
        apply_rootsift=not args.no_rootsift
    )


if __name__ == '__main__':
    main()

