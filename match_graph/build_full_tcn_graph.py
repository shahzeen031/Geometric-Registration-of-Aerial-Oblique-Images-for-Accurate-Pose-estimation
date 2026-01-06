#!/usr/bin/env python3
"""
Build Full-TCN Graph from Overlapping Pairs (Before SOC Filtering)

This script creates a graph representing all intersected match pairs
before Spatial Overlap Constraint (SOC) filtering.

Input: overlapping_pairs.csv (all pairs from footprint intersection tests)
Output: full_tcn_graph.gml
"""

import csv
import networkx as nx
import sys
import os

def build_full_tcn_graph(overlapping_pairs_csv, output_gml):
    """
    Build Full-TCN graph from overlapping pairs CSV.
    
    Args:
        overlapping_pairs_csv: Path to overlapping_pairs.csv
        output_gml: Path to output GML file
    
    Returns:
        NetworkX graph
    """
    print(f"Building Full-TCN graph from {overlapping_pairs_csv}...")
    
    # Create undirected graph
    G = nx.Graph()
    
    # Track unique image filenames and assign node IDs
    image_to_node = {}
    node_to_image = {}
    node_id = 0
    
    # Read pairs from CSV
    pair_count = 0
    with open(overlapping_pairs_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            target_filename = row['Target_Filename']
            neighbor_filename = row['Neighbor_Filename']
            
            # Convert .tif to .JPG for consistency
            target_img = target_filename.replace('.tif', '.JPG')
            neighbor_img = neighbor_filename.replace('.tif', '.JPG')
            
            # Add nodes if not already present
            if target_img not in image_to_node:
                image_to_node[target_img] = node_id
                node_to_image[node_id] = target_img
                G.add_node(node_id, label=target_img, id=target_img)
                node_id += 1
            
            if neighbor_img not in image_to_node:
                image_to_node[neighbor_img] = node_id
                node_to_image[node_id] = neighbor_img
                G.add_node(node_id, label=neighbor_img, id=neighbor_img)
                node_id += 1
            
            # Add edge (match pair)
            node_i = image_to_node[target_img]
            node_j = image_to_node[neighbor_img]
            
            # Avoid duplicate edges (undirected graph)
            if not G.has_edge(node_i, node_j):
                G.add_edge(node_i, node_j)
                pair_count += 1
    
    print(f"  Nodes (images): {G.number_of_nodes()}")
    print(f"  Edges (match pairs): {G.number_of_edges()}")
    print(f"  Total pairs in CSV: {pair_count}")
    
    # Save to GML
    print(f"\nSaving Full-TCN graph to {output_gml}...")
    nx.write_gml(G, output_gml)
    print(f"  Saved successfully!")
    
    return G


def main():
    """Main execution."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Build Full-TCN graph from overlapping pairs'
    )
    parser.add_argument('--input', type=str, 
                       default='footprints/overlapping_pairs.csv',
                       help='Input overlapping pairs CSV file')
    parser.add_argument('--output', type=str,
                       default='full_tcn_graph.gml',
                       help='Output GML graph file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)
    
    graph = build_full_tcn_graph(args.input, args.output)
    
    print("\n" + "=" * 80)
    print("Full-TCN Graph Summary")
    print("=" * 80)
    print(f"Nodes (images): {graph.number_of_nodes()}")
    print(f"Edges (match pairs): {graph.number_of_edges()}")
    print(f"Graph density: {nx.density(graph):.6f}")
    print(f"Average degree: {2 * graph.number_of_edges() / graph.number_of_nodes():.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()

