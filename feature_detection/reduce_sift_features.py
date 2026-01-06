#!/usr/bin/env python3
"""
Reduce SIFT Features Script
Selects top-K strongest features from existing SIFT feature files based on scores.
"""

import numpy as np
import os
from pathlib import Path
import argparse
from tqdm import tqdm


def select_topk_sift(keypoints_xy, descriptors, scores, scales=None, angles=None, k=8000):
    """
    Select top-K strongest SIFT features based on scores.
    
    Args:
        keypoints_xy: (N, 2) array of keypoint coordinates
        descriptors: (N, 128) array of SIFT descriptors
        scores: (N,) array of keypoint response scores
        scales: (N,) array of keypoint scales (optional)
        angles: (N,) array of keypoint angles (optional)
        k: Number of top features to keep
    
    Returns:
        Reduced arrays with top-K features
    """
    if len(scores) == 0:
        # Return empty arrays with correct shapes
        result = {
            'keypoints_xy': np.empty((0, 2), dtype=np.float32),
            'descriptors': np.empty((0, 128), dtype=np.float32),
            'scores': np.empty((0,), dtype=np.float32)
        }
        if scales is not None:
            result['scales'] = np.empty((0,), dtype=np.float32)
        if angles is not None:
            result['angles'] = np.empty((0,), dtype=np.float32)
        return result
    
    # Sort by scores in descending order and select top-K
    if len(scores) <= k:
        # Already have fewer than K features, return all
        idx = np.arange(len(scores))
    else:
        idx = np.argsort(scores)[::-1][:k]  # descending score, top-K
    
    result = {
        'keypoints_xy': keypoints_xy[idx].astype(np.float32),
        'descriptors': descriptors[idx].astype(np.float32),
        'scores': scores[idx].astype(np.float32)
    }
    
    if scales is not None:
        result['scales'] = scales[idx].astype(np.float32)
    if angles is not None:
        result['angles'] = angles[idx].astype(np.float32)
    
    return result


def process_sift_files(input_dir, output_dir=None, k=8000, backup=True):
    """
    Process all SIFT NPZ files and reduce to top-K features.
    
    Args:
        input_dir: Directory containing input SIFT NPZ files
        output_dir: Directory to save reduced NPZ files (if None, overwrites input)
        k: Number of top features to keep
        backup: Whether to create backup before overwriting (if output_dir is None)
    """
    input_path = Path(input_dir)
    sift_files = sorted(list(input_path.glob('*.npz')))
    
    if len(sift_files) == 0:
        print(f"WARNING: No NPZ files found in {input_dir}")
        return
    
    print(f"Found {len(sift_files)} SIFT feature files to process")
    print(f"Keeping top-{k} features per image")
    
    # Determine output directory
    if output_dir is None:
        output_path = input_path
        if backup:
            backup_path = input_path.parent / f"{input_path.name}_backup"
            print(f"Creating backup to {backup_path}...")
            import shutil
            if backup_path.exists():
                shutil.rmtree(backup_path)
            shutil.copytree(input_path, backup_path)
            print("Backup created successfully")
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each file
    successful = 0
    failed = 0
    total_features_before = 0
    total_features_after = 0
    
    for npz_file in tqdm(sift_files, desc="Processing files"):
        try:
            # Load existing features
            data = np.load(npz_file)
            
            keypoints_xy = data['keypoints_xy']
            descriptors = data['descriptors']
            scores = data['scores']
            scales = data.get('scales', None)
            angles = data.get('angles', None)
            
            total_features_before += len(scores)
            
            # Select top-K features
            reduced = select_topk_sift(
                keypoints_xy, descriptors, scores, scales, angles, k=k
            )
            
            total_features_after += len(reduced['scores'])
            
            # Save reduced features
            output_file = output_path / npz_file.name
            np.savez_compressed(
                str(output_file),
                **reduced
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
    print(f"\nFeature Reduction Statistics:")
    print(f"  Total features before: {total_features_before:,}")
    print(f"  Total features after: {total_features_after:,}")
    print(f"  Reduction ratio: {total_features_before/total_features_after:.2f}x")
    print(f"  Average features per image (before): {total_features_before/len(sift_files):.1f}")
    print(f"  Average features per image (after): {total_features_after/len(sift_files):.1f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description='Reduce SIFT features to top-K strongest features'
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
        default=None,
        help='Output directory for reduced NPZ files (if None, overwrites input)'
    )
    parser.add_argument(
        '--k',
        type=int,
        default=8000,
        help='Number of top features to keep per image (default: 8000)'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Skip backup creation when overwriting input files'
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.input):
        print(f"ERROR: Input directory does not exist: {args.input}")
        return
    
    print(f"Input directory: {args.input}")
    if args.output:
        print(f"Output directory: {args.output}")
    else:
        print(f"Output: Overwriting input files")
        if not args.no_backup:
            print(f"Backup will be created before overwriting")
    print(f"Top-K: {args.k}")
    print()
    
    # Process files
    process_sift_files(
        args.input,
        output_dir=args.output,
        k=args.k,
        backup=not args.no_backup
    )


if __name__ == '__main__':
    main()

