#!/usr/bin/env python3
"""
Build Reduced-TCN graph from image metadata and footprint data.

This script:
1. Reads GPS and relative altitude from image metadata
2. Extracts 4 corner coordinates from GeoTIFFs
3. Converts all coordinates to UTM (meters)
4. Computes projection centers (camera centers)
5. Computes footprint centroids
6. Computes direction vectors
7. Computes intersection angles for match pairs
8. Computes edge weights (angle + area)
9. Constructs Reduced-TCN graph
"""

import os
import glob
import json
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

try:
    import rasterio
    from rasterio.transform import xy
    from shapely.geometry import Polygon, Point
    from shapely.ops import transform
    import pyproj
    from pyproj import Transformer
    import networkx as nx
except ImportError as e:
    raise ImportError(f"Missing required package: {e}. Please install: pip install rasterio shapely pyproj networkx")


def get_utm_zone(longitude: float) -> int:
    """Determine UTM zone from longitude."""
    return int((longitude + 180) / 6) + 1


def latlon_to_utm(lat: float, lon: float, zone: Optional[int] = None) -> Tuple[float, float, int, str]:
    """
    Convert lat/lon to UTM coordinates in meters.
    
    Returns:
        (easting, northing, zone_number, zone_letter)
    """
    if zone is None:
        zone = get_utm_zone(lon)
    
    # Determine hemisphere
    hemisphere = 'north' if lat >= 0 else 'south'
    zone_letter = 'N' if lat >= 0 else 'S'
    
    # Create UTM CRS
    utm_crs = f'EPSG:{"326" if hemisphere == "north" else "327"}{zone:02d}'
    wgs84_crs = 'EPSG:4326'
    
    # Transform
    transformer = Transformer.from_crs(wgs84_crs, utm_crs, always_xy=True)
    easting, northing = transformer.transform(lon, lat)
    
    return easting, northing, zone, zone_letter


def read_image_metadata(image_dir: str, metadata_json_path: str = None) -> Dict[str, Dict]:
    """
    Read GPS and relative altitude from image metadata.
    
    Args:
        image_dir: Directory containing image files
        metadata_json_path: Optional path to metadata JSON file
    
    Returns:
        Dictionary mapping filename to metadata dict with keys:
        - gps_latitude
        - gps_longitude
        - relative_altitude
        - absolute_altitude (optional)
    """
    metadata = {}
    image_files = glob.glob(os.path.join(image_dir, "*.JPG")) + glob.glob(os.path.join(image_dir, "*.jpg"))
    
    print(f"Reading metadata from {len(image_files)} images...")
    
    # Try to read from a single metadata JSON file
    if metadata_json_path and os.path.exists(metadata_json_path):
        try:
            with open(metadata_json_path, 'r') as f:
                all_data = json.load(f)
                for filename, data in all_data.items():
                    if isinstance(data, dict):
                        # Handle GPS coordinates
                        lat = data.get('GPSLatitude', data.get('Composite:GPSLatitude', 0))
                        lon = data.get('GPSLongitude', data.get('Composite:GPSLongitude', 0))
                        
                        # Handle altitude (may have + prefix)
                        rel_alt_str = str(data.get('RelativeAltitude', data.get('XMP:RelativeAltitude', data.get('Composite:GPSAltitude', 0))))
                        abs_alt_str = str(data.get('AbsoluteAltitude', data.get('XMP:AbsoluteAltitude', data.get('Composite:GPSAltitude', 0))))
                        
                        # Remove + prefix if present
                        rel_alt = float(rel_alt_str.replace('+', '')) if rel_alt_str else 0.0
                        abs_alt = float(abs_alt_str.replace('+', '')) if abs_alt_str else 0.0
                        
                        metadata[filename] = {
                            'gps_latitude': float(lat),
                            'gps_longitude': float(lon),
                            'relative_altitude': rel_alt,
                            'absolute_altitude': abs_alt,
                        }
            print(f"Read metadata from JSON file: {len(metadata)} images")
        except Exception as e:
            print(f"Warning: Failed to read metadata from JSON file: {e}")
            import traceback
            traceback.print_exc()
    
    # If no JSON file or incomplete, try individual metadata files
    if not metadata:
        for image_path in image_files:
            filename = os.path.basename(image_path)
            base_name = os.path.splitext(filename)[0]
            
            # Check if there's a corresponding metadata JSON file
            metadata_json_path = os.path.join(image_dir, f"{base_name}_metadata.json")
            if os.path.exists(metadata_json_path):
                try:
                    with open(metadata_json_path, 'r') as f:
                        img_data = json.load(f)
                        if filename in img_data:
                            data = img_data[filename]
                            metadata[filename] = {
                                'gps_latitude': float(data.get('GPSLatitude', data.get('Composite:GPSLatitude', 0))),
                                'gps_longitude': float(data.get('GPSLongitude', data.get('Composite:GPSLongitude', 0))),
                                'relative_altitude': float(data.get('RelativeAltitude', data.get('XMP:RelativeAltitude', data.get('Composite:GPSAltitude', 0)))),
                                'absolute_altitude': float(data.get('AbsoluteAltitude', data.get('XMP:AbsoluteAltitude', data.get('Composite:GPSAltitude', 0)))),
                            }
                except Exception as e:
                    print(f"Warning: Failed to read metadata from {metadata_json_path}: {e}")
                    continue
    
    # If still no metadata, try to extract from images using exifread
    if not metadata:
        print("No metadata JSON files found. Attempting to extract from images...")
        try:
            import exifread
            for image_path in image_files:
                filename = os.path.basename(image_path)
                try:
                    with open(image_path, 'rb') as f:
                        tags = exifread.process_file(f)
                        if 'GPS GPSLatitude' in tags and 'GPS GPSLongitude' in tags:
                            lat = float(tags['GPS GPSLatitude'].values[0]) + \
                                  float(tags['GPS GPSLatitude'].values[1])/60 + \
                                  float(tags['GPS GPSLatitude'].values[2])/3600
                            if tags['GPS GPSLatitudeRef'].values == 'S':
                                lat = -lat
                            
                            lon = float(tags['GPS GPSLongitude'].values[0]) + \
                                  float(tags['GPS GPSLongitude'].values[1])/60 + \
                                  float(tags['GPS GPSLongitude'].values[2])/3600
                            if tags['GPS GPSLongitudeRef'].values == 'W':
                                lon = -lon
                            
                            # Try to get relative altitude
                            rel_alt = 0.0
                            if 'XMP RelativeAltitude' in tags:
                                rel_alt = float(tags['XMP RelativeAltitude'].values[0])
                            elif 'EXIF GPSAltitude' in tags:
                                rel_alt = float(tags['EXIF GPSAltitude'].values[0])
                            
                            metadata[filename] = {
                                'gps_latitude': lat,
                                'gps_longitude': lon,
                                'relative_altitude': rel_alt,
                                'absolute_altitude': rel_alt,  # Fallback
                            }
                except Exception as e:
                    print(f"Warning: Failed to extract metadata from {filename}: {e}")
                    continue
        except ImportError:
            print("Warning: exifread not available. Please install: pip install exifread")
    
    print(f"Successfully read metadata for {len(metadata)} images")
    return metadata


def get_geotiff_footprint_corners(geotiff_path: str) -> List[Tuple[float, float]]:
    """
    Extract 4 corner coordinates from a GeoTIFF file.
    
    Returns:
        List of 4 [lon, lat] corner coordinates
    """
    with rasterio.open(geotiff_path) as src:
        width = src.width
        height = src.height
        
        corners_pixel = [
            (0, 0),           # Top-left
            (width, 0),       # Top-right
            (width, height),  # Bottom-right
            (0, height)      # Bottom-left
        ]
        
        corners_geo = []
        for col, row in corners_pixel:
            lon, lat = xy(src.transform, row, col)
            corners_geo.append((lon, lat))
        
        return corners_geo


def compute_polygon_centroid(corners: List[Tuple[float, float]]) -> Tuple[float, float]:
    """
    Compute centroid of a polygon from corner coordinates.
    
    Args:
        corners: List of (lon, lat) or (x, y) coordinates
        
    Returns:
        (centroid_x, centroid_y)
    """
    poly = Polygon(corners)
    centroid = poly.centroid
    return centroid.x, centroid.y


def compute_direction_vector(projection_center: Tuple[float, float, float],
                            footprint_centroid: Tuple[float, float]) -> np.ndarray:
    """
    Compute direction vector from projection center to footprint centroid.
    
    Args:
        projection_center: (X, Y, Z) in meters
        footprint_centroid: (X, Y) in meters (Z=0 on ground plane)
        
    Returns:
        Direction vector as numpy array [X, Y, Z]
    """
    C = np.array(projection_center)
    P = np.array([footprint_centroid[0], footprint_centroid[1], 0.0])
    d = P - C
    return d


def compute_intersection_angle(d1: np.ndarray, d2: np.ndarray) -> float:
    """
    Compute intersection angle between two direction vectors.
    
    Args:
        d1, d2: Direction vectors
        
    Returns:
        Angle in degrees
    """
    # Normalize vectors
    d1_norm = d1 / (np.linalg.norm(d1) + 1e-10)
    d2_norm = d2 / (np.linalg.norm(d2) + 1e-10)
    
    # Dot product
    dot_product = np.clip(np.dot(d1_norm, d2_norm), -1.0, 1.0)
    
    # Angle in radians
    angle_rad = np.arccos(dot_product)
    
    # Convert to degrees
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg


def compute_angle_weight(angle_deg: float) -> float:
    """
    Compute angle weight according to paper's rule.
    
    w_angle(i,j) = cos(θ_ij) if θ_ij <= 90°, else 0
    """
    if angle_deg <= 90.0:
        return np.cos(np.radians(angle_deg))
    else:
        return 0.0


def compute_overlap_area(poly1_corners: List[Tuple[float, float]],
                        poly2_corners: List[Tuple[float, float]]) -> float:
    """
    Compute overlap area between two polygons.
    
    Args:
        poly1_corners, poly2_corners: Lists of (x, y) coordinates in meters
        
    Returns:
        Overlap area in square meters
    """
    poly1 = Polygon(poly1_corners)
    poly2 = Polygon(poly2_corners)
    
    if not poly1.is_valid:
        poly1 = poly1.buffer(0)
    if not poly2.is_valid:
        poly2 = poly2.buffer(0)
    
    intersection = poly1.intersection(poly2)
    
    if intersection.is_empty:
        return 0.0
    
    if intersection.geom_type == 'MultiPolygon':
        intersection = max(intersection.geoms, key=lambda p: p.area)
    
    return intersection.area


def build_reduced_tcn_graph(
    image_dir: str,
    geotiff_dir: str,
    match_pairs_csv: str,
    output_graph: str = None,
    weight_ratio: float = 0.5
) -> nx.Graph:
    """
    Build Reduced-TCN graph from image metadata and match pairs.
    
    Args:
        image_dir: Directory containing image files
        geotiff_dir: Directory containing GeoTIFF files
        match_pairs_csv: CSV file with match pairs (Target_Index, Neighbor_Index)
        output_graph: Path to save graph (optional)
        weight_ratio: R_w in [0,1] for combining area and angle weights
        
    Returns:
        NetworkX graph with nodes (images) and edges (match pairs) with weights
    """
    print("=" * 80)
    print("BUILDING REDUCED-TCN GRAPH")
    print("=" * 80)
    
    # Step 1: Read image metadata
    print("\n[Step 1] Reading image metadata...")
    # Try to find metadata JSON file
    metadata_json = None
    possible_paths = [
        os.path.join(image_dir, "images_metadata.json"),
        os.path.join(os.path.dirname(image_dir), "images_metadata.json"),
        "/cta/users/grad8/Drone-Footprints/images_metadata.json",
        "/cta/users/grad8/cv_project/images_metadata.json",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            metadata_json = path
            print(f"Found metadata JSON: {path}")
            break
    
    image_metadata = read_image_metadata(image_dir, metadata_json)
    
    if not image_metadata:
        raise ValueError("No image metadata found. Please check image directory.")
    
    # Step 2: Read GeoTIFF files and extract footprints
    print("\n[Step 2] Extracting footprint corners from GeoTIFFs...")
    geotiff_files = sorted(glob.glob(os.path.join(geotiff_dir, "*.tif")) + 
                          glob.glob(os.path.join(geotiff_dir, "*.tiff")))
    
    footprint_corners_geo = {}  # image_filename -> list of 4 (lon, lat) corners
    geotiff_to_image_map = {}  # geotiff_filename -> image_filename
    
    for geotiff_path in geotiff_files:
        geotiff_filename = os.path.basename(geotiff_path)
        base_name = os.path.splitext(geotiff_filename)[0]
        # Try both .JPG and .jpg
        image_filename_jpg = f"{base_name}.JPG"
        image_filename_jpg_lower = f"{base_name}.jpg"
        
        # Find which one exists in metadata
        image_filename = None
        if image_filename_jpg in image_metadata:
            image_filename = image_filename_jpg
        elif image_filename_jpg_lower in image_metadata:
            image_filename = image_filename_jpg_lower
        
        if image_filename:
            try:
                corners = get_geotiff_footprint_corners(geotiff_path)
                footprint_corners_geo[image_filename] = corners
                geotiff_to_image_map[geotiff_filename] = image_filename
            except Exception as e:
                print(f"Warning: Failed to extract corners from {geotiff_filename}: {e}")
                continue
    
    print(f"Extracted footprints for {len(footprint_corners_geo)} images")
    
    # Step 3: Determine UTM zone from first image
    if image_metadata:
        first_img = list(image_metadata.values())[0]
        lon = first_img['gps_longitude']
        lat = first_img['gps_latitude']
        utm_zone, utm_letter = get_utm_zone(lon), 'N' if lat >= 0 else 'S'
        print(f"\nUsing UTM Zone {utm_zone}{utm_letter}")
    
    # Step 4: Convert all coordinates to UTM (meters)
    print("\n[Step 3] Converting coordinates to UTM (meters)...")
    
    projection_centers = {}  # filename -> (X, Y, Z) in meters
    footprint_corners_utm = {}  # filename -> list of 4 (X, Y) corners in meters
    footprint_centroids_utm = {}  # filename -> (X, Y) in meters
    
    for image_filename, meta in image_metadata.items():
        # Convert GPS to UTM for projection center
        lat = meta['gps_latitude']
        lon = meta['gps_longitude']
        rel_alt = meta['relative_altitude']
        
        X, Y, zone, letter = latlon_to_utm(lat, lon, utm_zone)
        Z = rel_alt  # Relative altitude in meters
        projection_centers[image_filename] = (X, Y, Z)
        
        # Convert footprint corners to UTM
        if image_filename in footprint_corners_geo:
            corners_geo = footprint_corners_geo[image_filename]
            corners_utm = []
            for lon_corner, lat_corner in corners_geo:
                X_corner, Y_corner, _, _ = latlon_to_utm(lat_corner, lon_corner, utm_zone)
                corners_utm.append((X_corner, Y_corner))
            footprint_corners_utm[image_filename] = corners_utm
            
            # Compute centroid
            centroid_x, centroid_y = compute_polygon_centroid(corners_utm)
            footprint_centroids_utm[image_filename] = (centroid_x, centroid_y)
    
    print(f"Converted {len(projection_centers)} projection centers and {len(footprint_centroids_utm)} footprints")
    
    # Step 5: Compute direction vectors
    print("\n[Step 4] Computing direction vectors...")
    direction_vectors = {}
    for image_filename in projection_centers.keys():
        if image_filename in footprint_centroids_utm:
            C = projection_centers[image_filename]
            P = footprint_centroids_utm[image_filename]
            d = compute_direction_vector(C, P)
            direction_vectors[image_filename] = d
    
    print(f"Computed {len(direction_vectors)} direction vectors")
    
    # Step 6: Read match pairs
    print("\n[Step 5] Reading match pairs...")
    match_pairs = []
    
    # Create mapping from GeoTIFF filename to image filename
    geotiff_to_image = {}
    geotiff_files_sorted = sorted(glob.glob(os.path.join(geotiff_dir, "*.tif")) + 
                                  glob.glob(os.path.join(geotiff_dir, "*.tiff")))
    for geotiff_path in geotiff_files_sorted:
        geotiff_filename = os.path.basename(geotiff_path)
        base_name = os.path.splitext(geotiff_filename)[0]
        # Try both .JPG and .jpg
        image_filename_jpg = f"{base_name}.JPG"
        image_filename_jpg_lower = f"{base_name}.jpg"
        if image_filename_jpg in image_metadata:
            geotiff_to_image[geotiff_filename] = image_filename_jpg
        elif image_filename_jpg_lower in image_metadata:
            geotiff_to_image[geotiff_filename] = image_filename_jpg_lower
    
    with open(match_pairs_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t_geotiff = row.get('Target_Filename', '')
                n_geotiff = row.get('Neighbor_Filename', '')
                
                if t_geotiff in geotiff_to_image and n_geotiff in geotiff_to_image:
                    t_filename = geotiff_to_image[t_geotiff]
                    n_filename = geotiff_to_image[n_geotiff]
                    match_pairs.append((t_filename, n_filename))
                else:
                    # Fallback: try using indices
                    t_idx = int(row.get('Target_Index', -1))
                    n_idx = int(row.get('Neighbor_Index', -1))
                    if t_idx >= 0 and n_idx >= 0:
                        if t_idx < len(geotiff_files_sorted) and n_idx < len(geotiff_files_sorted):
                            t_geotiff = os.path.basename(geotiff_files_sorted[t_idx])
                            n_geotiff = os.path.basename(geotiff_files_sorted[n_idx])
                            if t_geotiff in geotiff_to_image and n_geotiff in geotiff_to_image:
                                t_filename = geotiff_to_image[t_geotiff]
                                n_filename = geotiff_to_image[n_geotiff]
                                match_pairs.append((t_filename, n_filename))
            except (KeyError, ValueError) as e:
                print(f"Warning: Skipping invalid row: {e}")
                continue
    
    print(f"Loaded {len(match_pairs)} match pairs")
    
    # Step 7: Compute intersection angles and weights
    print("\n[Step 6] Computing intersection angles and weights...")
    
    angles = {}
    angle_weights = {}
    overlap_areas = {}
    
    for t_filename, n_filename in match_pairs:
        if t_filename not in direction_vectors or n_filename not in direction_vectors:
            continue
        
        d1 = direction_vectors[t_filename]
        d2 = direction_vectors[n_filename]
        
        # Compute angle
        angle_deg = compute_intersection_angle(d1, d2)
        angles[(t_filename, n_filename)] = angle_deg
        
        # Compute angle weight
        w_angle = compute_angle_weight(angle_deg)
        angle_weights[(t_filename, n_filename)] = w_angle
        
        # Compute overlap area
        if t_filename in footprint_corners_utm and n_filename in footprint_corners_utm:
            area = compute_overlap_area(
                footprint_corners_utm[t_filename],
                footprint_corners_utm[n_filename]
            )
            overlap_areas[(t_filename, n_filename)] = area
    
    print(f"Computed angles and weights for {len(angles)} pairs")
    
    # Step 8: Normalize overlap areas
    print("\n[Step 7] Normalizing overlap areas...")
    if overlap_areas:
        area_max = max(overlap_areas.values())
        area_weights = {pair: area / area_max for pair, area in overlap_areas.items()}
    else:
        area_weights = {}
    
    # Step 9: Compute final edge weights
    print("\n[Step 8] Computing final edge weights...")
    edge_weights = {}
    for pair in angles.keys():
        w_area = area_weights.get(pair, 0.0)
        w_angle = angle_weights.get(pair, 0.0)
        w_final = weight_ratio * w_area + (1 - weight_ratio) * w_angle
        edge_weights[pair] = w_final
    
    # Step 10: Construct graph
    print("\n[Step 9] Constructing Reduced-TCN graph...")
    G = nx.Graph()
    
    # Add nodes (images)
    for image_filename in projection_centers.keys():
        pc = projection_centers[image_filename]
        fc = footprint_centroids_utm.get(image_filename, (0, 0))
        dv = direction_vectors.get(image_filename, np.array([0, 0, 0]))
        
        G.add_node(image_filename, 
                  projection_center_x=float(pc[0]),
                  projection_center_y=float(pc[1]),
                  projection_center_z=float(pc[2]),
                  footprint_centroid_x=float(fc[0]),
                  footprint_centroid_y=float(fc[1]),
                  direction_vector_x=float(dv[0]),
                  direction_vector_y=float(dv[1]),
                  direction_vector_z=float(dv[2]))
    
    # Add edges (match pairs) with weights
    for (t_filename, n_filename), weight in edge_weights.items():
        G.add_edge(t_filename, n_filename,
                  weight=float(weight),
                  angle=float(angles.get((t_filename, n_filename), 0)),
                  angle_weight=float(angle_weights.get((t_filename, n_filename), 0)),
                  area=float(overlap_areas.get((t_filename, n_filename), 0)),
                  area_weight=float(area_weights.get((t_filename, n_filename), 0)))
    
    print(f"Graph constructed: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Save graph if requested
    if output_graph:
        nx.write_gml(G, output_graph)
        print(f"\nGraph saved to: {output_graph}")
    
    return G


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Build Reduced-TCN graph from image metadata and match pairs')
    parser.add_argument('image_dir', type=str, help='Directory containing image files')
    parser.add_argument('geotiff_dir', type=str, help='Directory containing GeoTIFF files')
    parser.add_argument('match_pairs_csv', type=str, help='CSV file with match pairs')
    parser.add_argument('-o', '--output', type=str, default=None,
                       help='Output graph file (GML format)')
    parser.add_argument('-R', '--weight-ratio', type=float, default=0.5,
                       help='Weight ratio R_w for combining area and angle weights (default: 0.5)')
    
    args = parser.parse_args()
    
    try:
        graph = build_reduced_tcn_graph(
            image_dir=args.image_dir,
            geotiff_dir=args.geotiff_dir,
            match_pairs_csv=args.match_pairs_csv,
            output_graph=args.output,
            weight_ratio=args.weight_ratio
        )
        print("\n" + "=" * 80)
        print("SUCCESS: Reduced-TCN graph built successfully!")
        print("=" * 80)
        print(f"Nodes: {graph.number_of_nodes()}")
        print(f"Edges: {graph.number_of_edges()}")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

