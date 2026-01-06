#!/usr/bin/env python3
"""
SuperPoint Feature Detection Script
Detects SuperPoint features on all images in the input directory and saves results as NPZ files.
"""

import cv2
import torch
import torch.nn as nn
import numpy as np
import os
from pathlib import Path
import argparse
from tqdm import tqdm
import urllib.request


# SuperPoint model definition (simplified)
class SuperPoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, 256, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        c4 = x
        pa = self.convPa(c4)
        pa = self.relu(pa)
        pa = self.convPb(pa)
        pb = self.convDa(c4)
        pb = self.relu(pb)
        pb = self.convDb(pb)
        return pa, pb


def nms_fast(in_corners, H, W, dist_thresh):
    grid = np.zeros((H, W)).astype(int)
    inds = np.zeros((H, W)).astype(int)
    inds1 = np.argsort(-in_corners[2, :])
    corners = in_corners[:, inds1]
    rcorners = []
    suppressed = np.zeros(len(corners[2]))
    for i, pt in enumerate(corners.T):
        if suppressed[i] == 1:
            continue
        rcorners.append(pt)
        if len(rcorners) >= 5000:
            break
        gridy = int(np.floor(pt[0]))
        gridx = int(np.floor(pt[1]))
        if gridy < 0 or gridy >= H or gridx < 0 or gridx >= W:
            continue
        grid[gridy, gridx] = 1
        inds[gridy, gridx] = i
        for y in range(max(0, gridy - dist_thresh), min(H, gridy + dist_thresh + 1)):
            for x in range(max(0, gridx - dist_thresh), min(W, gridx + dist_thresh + 1)):
                if grid[y, x] == 1 and (y != gridy or x != gridx):
                    suppressed[inds[y, x]] = 1
    out_corners = np.array(rcorners).T
    return out_corners


def get_superpoint_model(device="cuda"):
    """Load SuperPoint model with pretrained weights"""
    model = SuperPoint().to(device).eval()
    # Try to load pretrained weights from torch.hub or use default initialization
    try:
        # Try loading from a common source
        checkpoint_url = "https://github.com/magicleap/SuperPointPretrainedNetwork/raw/master/superpoint_v1.pth"
        checkpoint_path = os.path.expanduser("~/.cache/superpoint_v1.pth")
        if not os.path.exists(checkpoint_path):
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            print(f"Downloading SuperPoint weights from {checkpoint_url}...")
            urllib.request.urlretrieve(checkpoint_url, checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint)
        print("Loaded pretrained SuperPoint weights")
    except Exception as e:
        print(f"Warning: Could not load pretrained weights: {e}")
        print("Using randomly initialized model (results may be poor)")
    return model


def superpoint_extract(image_path, model, max_kpts=4096, device="cuda"):
    """
    Extract SuperPoint features from an image.
    
    Args:
        image_path: Path to the image file
        model: SuperPoint model
        max_kpts: Maximum number of keypoints to keep (default: 4096)
        device: Device to use ('cuda' or 'cpu')
    
    Returns:
        keypoints_xy: (N, 2) array of keypoint coordinates (x, y)
        descriptors: (N, 256) array of SuperPoint descriptors
        scores: (N,) array of keypoint confidence scores
    """
    # Load grayscale image
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    
    H, W = img.shape
    # Convert to torch tensor [1,1,H,W] in [0,1]
    t = torch.from_numpy(img).float()[None, None] / 255.0
    t = t.to(device)
    
    # Extract features
    with torch.inference_mode():
        semi, desc = model(t)
    
    # Process keypoints
    dense = torch.softmax(semi, dim=1)
    nodust = dense[:, :-1, :, :]
    Hc, Wc = nodust.shape[2], nodust.shape[3]
    nodust = nodust.permute(0, 2, 3, 1)
    heatmap = nodust.reshape(-1, Hc, Wc, 8, 8)
    heatmap = heatmap.permute(0, 1, 3, 2, 4)
    heatmap = heatmap.reshape(-1, Hc * 8, Wc * 8)
    
    # Extract keypoints
    xs, ys = np.where(heatmap[0].cpu().numpy() > 0.015)
    if len(xs) == 0:
        return (np.empty((0, 2), dtype=np.float32),
                np.empty((0, 256), dtype=np.float32),
                np.empty((0,), dtype=np.float32))
    
    pts = np.zeros((3, len(xs)))
    pts[0, :] = ys
    pts[1, :] = xs
    pts[2, :] = heatmap[0, xs, ys]
    
    # NMS
    pts = nms_fast(pts, H, W, dist_thresh=4)
    if pts.shape[1] == 0:
        return (np.empty((0, 2), dtype=np.float32),
                np.empty((0, 256), dtype=np.float32),
                np.empty((0,), dtype=np.float32))
    
    # Keep top-K
    if pts.shape[1] > max_kpts:
        idx = np.argsort(-pts[2, :])[:max_kpts]
        pts = pts[:, idx]
    
    keypoints_xy = pts[:2, :].T.astype(np.float32)
    scores = pts[2, :].astype(np.float32)
    
    # Extract descriptors
    samp_pts = torch.from_numpy(pts[:2, :].copy()).float().to(device)
    samp_pts[0, :] = (samp_pts[0, :] / (float(W) / 2.0)) - 1.0
    samp_pts[1, :] = (samp_pts[1, :] / (float(H) / 2.0)) - 1.0
    samp_pts = samp_pts.transpose(0, 1).contiguous()
    samp_pts = samp_pts.view(1, 1, -1, 2)
    
    desc = torch.nn.functional.grid_sample(desc, samp_pts, align_corners=True)
    desc = desc[0, :, 0, :].cpu().numpy().transpose()
    desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8)
    descriptors = desc.astype(np.float32)
    
    return keypoints_xy, descriptors, scores


def process_images(input_dir, output_dir, max_kpts=4096, device="cuda", image_extensions=None):
    """
    Process all images in input directory and save SuperPoint features.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save NPZ files
        max_kpts: Maximum number of keypoints per image
        device: Device to use ('cuda' or 'cpu')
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
    print(f"Using device: {device}")
    print(f"Max keypoints per image: {max_kpts}")
    
    # Check device availability
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA not available, falling back to CPU")
        device = "cpu"
    
    # Load SuperPoint model once
    print("Loading SuperPoint model...")
    model = get_superpoint_model(device=device)
    print("Model loaded successfully")
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            # Extract features
            keypoints_xy, descriptors, scores = superpoint_extract(
                image_path, model, max_kpts=max_kpts, device=device
            )
            
            # Create output filename (same name as input, but with .npz extension)
            image_name = image_path.stem  # filename without extension
            output_path = Path(output_dir) / f"{image_name}.npz"
            
            # Save as NPZ file
            np.savez_compressed(
                str(output_path),
                keypoints_xy=keypoints_xy,
                descriptors=descriptors,
                scores=scores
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
        description='Detect SuperPoint features on images and save as NPZ files'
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
        default='/cta/users/grad8/cv_project/feature detection/features_output/superpointoutput',
        help='Output directory for NPZ files (default: feature detection/features_output/superpointoutput)'
    )
    parser.add_argument(
        '--max-kpts',
        type=int,
        default=4096,
        help='Maximum number of keypoints per image (default: 4096)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use for processing (default: cuda)'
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
    process_images(args.input, args.output, max_kpts=args.max_kpts, device=args.device)


if __name__ == '__main__':
    main()

