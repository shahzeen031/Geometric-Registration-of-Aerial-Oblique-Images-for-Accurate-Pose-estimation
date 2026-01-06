#!/usr/bin/env python3
"""
MST-Expansion Algorithm for Connection Network Enhancement.

This script:
1. Computes MST (Minimum Spanning Tree) from Reduced-TCN graph
2. Initializes g_mst_expansion as the MST
3. For each vertex, performs expansion operation:
   - Determines expansion direction using eigenvector analysis
   - Searches existing connections in expansion regions
   - Searches expansion candidates in g_tcn
   - Executes candidate expansion
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Set, Optional
from collections import defaultdict
import math

try:
    from scipy.spatial.distance import cdist
    from scipy.linalg import svd
except ImportError:
    raise ImportError("Please install scipy: pip install scipy")


def compute_mst(graph: nx.Graph, weight_attribute: str = 'weight') -> nx.Graph:
    """
    Compute Maximum Spanning Tree (MST) from graph.
    
    Uses negative weights: NetworkX MST minimizes, so minimizing -weight 
    gives maximum weight spanning tree.
    
    Args:
        graph: Input graph (Reduced-TCN)
        weight_attribute: Edge attribute to use as weight
        
    Returns:
        MST graph (subgraph of input graph)
    """
    # For maximum spanning tree, use negative weights
    # NetworkX MST minimizes, so minimizing -weight gives maximum weight tree
    G_inv = nx.Graph()
    G_inv.add_nodes_from(graph.nodes(data=True))
    
    for u, v in graph.edges():
        weight = graph[u][v].get(weight_attribute, 1.0)
        G_inv.add_edge(u, v, w=-weight)
    
    # Compute MST using negative weights (which gives maximum spanning tree)
    mst_edges = nx.minimum_spanning_tree(G_inv, weight='w').edges()
    
    # Create MST graph with original edge attributes
    mst = nx.Graph()
    mst.add_nodes_from(graph.nodes(data=True))
    
    for u, v in mst_edges:
        # Copy all edge attributes from original graph
        if graph.has_edge(u, v):
            mst.add_edge(u, v, **graph[u][v])
        elif graph.has_edge(v, u):
            mst.add_edge(u, v, **graph[v][u])
    
    return mst


def get_vertex_coordinates(graph: nx.Graph, vertex: str) -> Tuple[float, float]:
    """
    Get ground coordinates (X, Y) of a vertex from graph.
    
    Args:
        graph: Graph containing vertex
        vertex: Vertex identifier
        
    Returns:
        (X, Y) coordinates in meters
    """
    node_data = graph.nodes[vertex]
    # Use footprint centroid as ground coordinates
    x = node_data.get('footprint_centroid_x', 0.0)
    y = node_data.get('footprint_centroid_y', 0.0)
    return (x, y)


def compute_expansion_direction(graph_mst: nx.Graph, graph_tcn: nx.Graph, 
                                vertex: str, k_neighbors: int = 5) -> Tuple[np.ndarray, float, float]:
    """
    Determine expansion direction using eigenvector analysis.
    
    Step 1: Determine expansion direction in g_mst_expansion.
    
    Process:
    1. Get incident neighbors of current vertex from g_mst_expansion
    2. If insufficient, also get k nearest neighbors from g_tcn
    3. Compute covariance matrix using ground coordinates
    4. Perform SVD decomposition
    5. Get spanning direction (eigenvector of max eigenvalue)
    6. Get expansion direction (eigenvector of min eigenvalue)
    
    Args:
        graph_mst: Graph g_mst_expansion
        graph_tcn: Original Reduced-TCN graph (for additional neighbors)
        vertex: Current vertex
        k_neighbors: Number of additional neighbors to use from g_tcn
        
    Returns:
        (expansion_direction, max_eigenvalue, min_eigenvalue)
        Returns (None, None, None) if insufficient neighbors
    """
    # Get incident neighbors from MST
    mst_neighbors = list(graph_mst.neighbors(vertex))
    
    # Get coordinates of current vertex
    v_coord = get_vertex_coordinates(graph_mst, vertex)
    coords = [v_coord]
    
    # Add MST neighbors
    for neighbor in mst_neighbors:
        n_coord = get_vertex_coordinates(graph_mst, neighbor)
        coords.append(n_coord)
    
    # If still insufficient, add k nearest neighbors from g_tcn
    if len(coords) < 3:
        tcn_neighbors = list(graph_tcn.neighbors(vertex))
        # Get distances and sort
        neighbor_distances = []
        for n in tcn_neighbors:
            if n not in mst_neighbors:  # Don't duplicate
                n_coord = get_vertex_coordinates(graph_tcn, n)
                dist = np.linalg.norm(np.array(n_coord) - np.array(v_coord))
                neighbor_distances.append((n, dist, n_coord))
        
        # Sort by distance and take k nearest
        neighbor_distances.sort(key=lambda x: x[1])
        for n, dist, n_coord in neighbor_distances[:k_neighbors]:
            coords.append(n_coord)
            if len(coords) >= 3:
                break
    
    if len(coords) < 3:
        # Need at least 3 points for meaningful eigenvector analysis
        return None, None, None
    
    # Convert to numpy array: N x 2
    coords_array = np.array(coords)
    
    # Center the coordinates
    mean_coord = np.mean(coords_array, axis=0)
    centered_coords = coords_array - mean_coord
    
    # Compute covariance matrix
    cov_matrix = np.cov(centered_coords.T)
    
    # Perform SVD decomposition
    # For symmetric PSD matrices (covariance), singular values ARE eigenvalues
    U, s, Vt = svd(cov_matrix)
    
    # Eigenvalues are the singular values (NOT squared for covariance matrices)
    eigenvalues = s
    
    # Sort by eigenvalue (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = Vt.T[:, idx]
    
    # Spanning direction: eigenvector of maximum eigenvalue
    spanning_direction = eigenvectors[:, 0]
    
    # Expansion direction: eigenvector of minimum eigenvalue
    expansion_direction = eigenvectors[:, -1]
    
    max_ev = eigenvalues[0]
    min_ev = eigenvalues[-1]
    
    return expansion_direction, max_ev, min_ev


def check_eigenvalue_ratio(max_ev: float, min_ev: float, threshold: float = 1.2) -> bool:
    """
    Check if expansion should be skipped based on eigenvalue ratio.
    
    Equation (8): Skip if distribution is close to isotropic (nearly circular).
    
    Skip if: (max_ev / (min_ev + ε)) <= Re
    This means the spatial distribution is nearly isotropic (no clear direction).
    
    Args:
        max_ev: Maximum eigenvalue
        min_ev: Minimum eigenvalue
        threshold: Re (threshold of eigenvalue ratio, should be >= 1.0, typically 1.2-2.0)
        
    Returns:
        True if expansion should be skipped (isotropic distribution), False otherwise
    """
    epsilon = 1e-12
    
    if min_ev <= 0 or max_ev <= 0:
        return True  # Skip if eigenvalues are zero or negative
    
    # Compute ratio: max_ev / (min_ev + ε)
    ratio = max_ev / (min_ev + epsilon)
    
    # If ratio <= threshold, distribution is nearly isotropic, skip expansion
    return ratio <= threshold


def point_in_wedge(point_coord: Tuple[float, float],
                   vertex_coord: Tuple[float, float],
                   direction: np.ndarray,
                   angle: float) -> bool:
    """
    Check if a point is in an angular wedge region.
    
    A point is in the wedge if the angle between the direction vector
    and the vector from vertex to point is <= angle.
    
    Uses dot product threshold: u · d >= cos(α) for efficiency and stability.
    
    Args:
        point_coord: Coordinates of point to check (X, Y)
        vertex_coord: Coordinates of vertex (X, Y)
        direction: Direction vector of wedge center (normalized)
        angle: Half-angle of wedge in degrees
        
    Returns:
        True if point is in wedge, False otherwise
    """
    # Vector from vertex to point
    vec_to_point = np.array([point_coord[0] - vertex_coord[0],
                            point_coord[1] - vertex_coord[1]])
    
    # Normalize
    vec_norm = np.linalg.norm(vec_to_point)
    if vec_norm < 1e-10:
        return False  # Point is at vertex
    
    vec_to_point_norm = vec_to_point / vec_norm
    
    # Normalize direction
    dir_norm = direction / (np.linalg.norm(direction) + 1e-10)
    
    # Compute dot product
    dot_product = np.clip(np.dot(vec_to_point_norm, dir_norm), -1.0, 1.0)
    
    # Use dot product threshold: u · d >= cos(α)
    # This is equivalent to angle <= α but more stable and efficient
    cos_angle = np.cos(np.radians(angle))
    
    # Point is in wedge if dot_product >= cos(angle)
    return dot_product >= cos_angle




def search_existing_connections(graph: nx.Graph,
                                vertex: str,
                                expansion_direction: np.ndarray,
                                alpha: float) -> Tuple[int, int]:
    """
    Search existing connections in expansion regions.
    
    Step 2: Search existed edge connections in g_mst_expansion.
    
    Uses two wedges:
    - Region 1: Within angle α of +expansion_direction
    - Region 2: Within angle α of -expansion_direction
    
    Args:
        graph: Graph g_mst_expansion
        vertex: Current vertex
        expansion_direction: Expansion direction vector
        alpha: Half-angle of wedge in degrees
        
    Returns:
        (count_region1, count_region2) - Number of existing connections in each region
    """
    vertex_coord = get_vertex_coordinates(graph, vertex)
    neighbors = list(graph.neighbors(vertex))
    
    count1 = 0
    count2 = 0
    
    # Normalize expansion direction
    exp_dir_norm = expansion_direction / (np.linalg.norm(expansion_direction) + 1e-10)
    
    for neighbor in neighbors:
        neighbor_coord = get_vertex_coordinates(graph, neighbor)
        
        # Region 1: +expansion_direction
        if point_in_wedge(neighbor_coord, vertex_coord, exp_dir_norm, alpha):
            count1 += 1
        
        # Region 2: -expansion_direction
        if point_in_wedge(neighbor_coord, vertex_coord, -exp_dir_norm, alpha):
            count2 += 1
    
    return count1, count2


def search_expansion_candidates(graph_tcn: nx.Graph,
                               graph_mst_exp: nx.Graph,
                               vertex: str,
                               expansion_direction: np.ndarray,
                               alpha: float) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """
    Search expansion candidates in g_tcn.
    
    Step 3: Search candidates in expansion regions.
    
    A candidate is:
    - A vertex that is connected to current vertex in g_tcn
    - But NOT connected in g_mst_exp
    - Located in one of the expansion regions (wedges)
    
    Args:
        graph_tcn: Original Reduced-TCN graph
        graph_mst_exp: MST-Expansion graph
        vertex: Current vertex
        expansion_direction: Expansion direction vector
        alpha: Half-angle of wedge in degrees
        
    Returns:
        (candidates_region1, candidates_region2)
        Each is a list of (candidate_vertex, edge_weight) tuples, sorted by weight (descending)
    """
    vertex_coord = get_vertex_coordinates(graph_tcn, vertex)
    
    # Get neighbors in g_tcn
    neighbors_tcn = list(graph_tcn.neighbors(vertex))
    
    candidates1 = []
    candidates2 = []
    
    # Normalize expansion direction
    exp_dir_norm = expansion_direction / (np.linalg.norm(expansion_direction) + 1e-10)
    
    for neighbor in neighbors_tcn:
        # Check if edge exists in g_mst_exp
        if graph_mst_exp.has_edge(vertex, neighbor):
            continue  # Already in g_mst_exp, skip
        
        neighbor_coord = get_vertex_coordinates(graph_tcn, neighbor)
        
        # Get edge weight
        if graph_tcn.has_edge(vertex, neighbor):
            weight = graph_tcn[vertex][neighbor].get('weight', 0.0)
        else:
            continue
        
        # Check which region the candidate is in (using wedges)
        # Region 1: +expansion_direction
        in_region1 = point_in_wedge(neighbor_coord, vertex_coord, exp_dir_norm, alpha)
        # Region 2: -expansion_direction
        in_region2 = point_in_wedge(neighbor_coord, vertex_coord, -exp_dir_norm, alpha)
        
        if in_region1:
            candidates1.append((neighbor, weight))
        if in_region2:
            candidates2.append((neighbor, weight))
    
    # Sort by edge weight (descending)
    candidates1.sort(key=lambda x: x[1], reverse=True)
    candidates2.sort(key=lambda x: x[1], reverse=True)
    
    return candidates1, candidates2


def execute_candidate_expansion(graph_mst_exp: nx.Graph,
                               graph_tcn: nx.Graph,
                               vertex: str,
                               candidates: List[Tuple[str, float]],
                               max_to_add: int,
                               added_neighbors: Set[str]) -> int:
    """
    Execute candidate expansion.
    
    Step 4: Expand image connections in expansion regions.
    
    Args:
        graph_mst_exp: MST-Expansion graph (will be modified)
        graph_tcn: Original Reduced-TCN graph
        vertex: Current vertex
        candidates: List of (candidate_vertex, edge_weight) tuples
        max_to_add: Maximum number of edges to add (Te - existing_count)
        added_neighbors: Set of neighbors already added (to prevent duplicates)
        
    Returns:
        Number of edges added
    """
    edges_added = 0
    
    for candidate, weight in candidates:
        if edges_added >= max_to_add:
            break
        
        # Skip if already added (prevents double-adding from overlapping regions)
        if candidate in added_neighbors:
            continue
        
        # Skip if edge already exists in g_mst_exp
        if graph_mst_exp.has_edge(vertex, candidate):
            continue
        
        # Add edge from g_tcn to g_mst_exp
        if graph_tcn.has_edge(vertex, candidate):
            # Copy edge attributes from g_tcn
            edge_attrs = graph_tcn[vertex][candidate].copy()
            graph_mst_exp.add_edge(vertex, candidate, **edge_attrs)
            added_neighbors.add(candidate)
            edges_added += 1
    
    return edges_added


def mst_expansion(graph_tcn: nx.Graph,
                 expansion_threshold: int = 1,
                 eigenvalue_ratio_threshold: float = 0.1,
                 expansion_angle: float = 45.0,
                 weight_attribute: str = 'weight') -> nx.Graph:
    """
    MST-Expansion algorithm for Connection Network Enhancement.
    
    Main algorithm:
    1. Compute MST from g_tcn
    2. Initialize g_mst_expansion as MST
    3. For each vertex in g_mst_expansion:
       a. Determine expansion direction
       b. Search existing connections
       c. Search expansion candidates
       d. Execute candidate expansion
    
    Args:
        graph_tcn: Reduced-TCN graph (g_tcn)
        expansion_threshold: Te - Maximum edges to add per expansion region
        eigenvalue_ratio_threshold: Re - Threshold for eigenvalue ratio (Equation 8)
        expansion_angle: α - Rotation angle for expansion regions (degrees)
        weight_attribute: Edge attribute to use as weight
        
    Returns:
        Enhanced graph (g_mst_expansion)
    """
    print("=" * 80)
    print("MST-EXPANSION ALGORITHM")
    print("=" * 80)
    
    # Step 1: Compute MST
    print("\n[Step 1] Computing Minimum Spanning Tree...")
    graph_mst_exp = compute_mst(graph_tcn, weight_attribute)
    print(f"MST computed: {graph_mst_exp.number_of_nodes()} nodes, {graph_mst_exp.number_of_edges()} edges")
    
    initial_edges = graph_mst_exp.number_of_edges()
    
    # Step 2: For each vertex, perform expansion operation
    print(f"\n[Step 2] Performing expansion operations...")
    print(f"Parameters:")
    print(f"  Expansion threshold (Te): {expansion_threshold}")
    print(f"  Eigenvalue ratio threshold (Re): {eigenvalue_ratio_threshold}")
    print(f"  Expansion angle (α): {expansion_angle}°")
    
    vertices = list(graph_mst_exp.nodes())
    total_expansions = 0
    skipped_eigenvalue = 0
    skipped_connections = 0
    
    for i, vertex in enumerate(vertices):
        if (i + 1) % 50 == 0:
            print(f"Processing vertex {i + 1}/{len(vertices)}...")
        
        # Step 2a: Determine expansion direction
        expansion_dir, max_ev, min_ev = compute_expansion_direction(
            graph_mst_exp, graph_tcn, vertex, k_neighbors=5
        )
        
        if expansion_dir is None:
            continue  # Insufficient neighbors
        
        # Check eigenvalue ratio (Equation 8)
        if check_eigenvalue_ratio(max_ev, min_ev, eigenvalue_ratio_threshold):
            skipped_eigenvalue += 1
            continue  # Skip expansion (isotropic distribution)
        
        # Step 2b: Search existing connections in expansion regions (wedges)
        count1, count2 = search_existing_connections(
            graph_mst_exp, vertex, expansion_dir, expansion_angle
        )
        
        # Skip if both regions have enough connections
        if count1 >= expansion_threshold and count2 >= expansion_threshold:
            skipped_connections += 1
            continue
        
        # Step 2c: Search expansion candidates
        candidates1, candidates2 = search_expansion_candidates(
            graph_tcn, graph_mst_exp, vertex, expansion_dir, expansion_angle
        )
        
        # Step 2e: Execute expansion for region 1
        # Track added neighbors to prevent double-adding
        added_neighbors = set()
        
        if count1 < expansion_threshold:
            max_to_add_1 = expansion_threshold - count1
            added1 = execute_candidate_expansion(
                graph_mst_exp, graph_tcn, vertex, candidates1, 
                max_to_add_1, added_neighbors
            )
            total_expansions += added1
        
        # Step 2f: Execute expansion for region 2
        if count2 < expansion_threshold:
            max_to_add_2 = expansion_threshold - count2
            added2 = execute_candidate_expansion(
                graph_mst_exp, graph_tcn, vertex, candidates2,
                max_to_add_2, added_neighbors
            )
            total_expansions += added2
    
    final_edges = graph_mst_exp.number_of_edges()
    edges_added = final_edges - initial_edges
    
    # Compute validation metrics
    # For MST, average degree should be ~2.0 (tree structure)
    # After expansion, it should increase
    degrees_after = [graph_mst_exp.degree(n) for n in graph_mst_exp.nodes()]
    degree1_after = sum(1 for d in degrees_after if d == 1)
    
    # Estimate nodes expanded (vertices that had expansion operations)
    nodes_expanded = len(vertices) - skipped_eigenvalue - skipped_connections
    
    print(f"\n" + "=" * 80)
    print("EXPANSION COMPLETE")
    print("=" * 80)
    print(f"Initial MST edges: {initial_edges}")
    print(f"Final edges: {final_edges}")
    print(f"Edges added: {edges_added}")
    print(f"Total expansions: {total_expansions}")
    print(f"Skipped (eigenvalue ratio): {skipped_eigenvalue}")
    print(f"Skipped (sufficient connections): {skipped_connections}")
    print(f"\nValidation Metrics:")
    print(f"  Average degree (MST): ~2.00 (tree structure)")
    print(f"  Average degree (after): {np.mean(degrees_after):.2f}")
    print(f"  Nodes with degree 1 (after): {degree1_after}")
    print(f"  Nodes processed: {len(vertices)}")
    print(f"  Nodes expanded: {nodes_expanded} ({100*nodes_expanded/len(vertices):.1f}%)")
    print(f"  Enhancement ratio: {100*edges_added/initial_edges:.1f}%")
    
    return graph_mst_exp


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='MST-Expansion algorithm for Connection Network Enhancement')
    parser.add_argument('input_graph', type=str, help='Input Reduced-TCN graph (GML format)')
    parser.add_argument('-o', '--output', type=str, default='mst_expansion_graph.gml',
                       help='Output graph file (GML format)')
    parser.add_argument('-Te', '--expansion-threshold', type=int, default=1,
                       help='Expansion threshold Te (default: 1)')
    parser.add_argument('-Re', '--eigenvalue-threshold', type=float, default=1.2,
                       help='Eigenvalue ratio threshold Re (default: 1.2, should be >= 1.0)')
    parser.add_argument('-alpha', '--expansion-angle', type=float, default=45.0,
                       help='Expansion angle α in degrees (default: 45.0)')
    
    args = parser.parse_args()
    
    try:
        print(f"Loading graph from: {args.input_graph}")
        graph_tcn = nx.read_gml(args.input_graph)
        print(f"Loaded graph: {graph_tcn.number_of_nodes()} nodes, {graph_tcn.number_of_edges()} edges")
        
        graph_mst_exp = mst_expansion(
            graph_tcn,
            expansion_threshold=args.expansion_threshold,
            eigenvalue_ratio_threshold=args.eigenvalue_threshold,
            expansion_angle=args.expansion_angle
        )
        
        # Save graph
        nx.write_gml(graph_mst_exp, args.output)
        print(f"\nEnhanced graph saved to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

