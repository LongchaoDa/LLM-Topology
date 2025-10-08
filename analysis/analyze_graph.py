import matplotlib.pyplot as plt
import networkx as nx
import re
import os

def parse_structure(structure):
    pattern = r"\[([^\]]+)\]"
    matches = re.findall(pattern, structure)
    
    edges = []
    nodes = {}

    for match in matches:
        parts = match.split(', ')
        source = parts[0].replace('Node', '')
        target = parts[1].replace('Node', '').replace('*', '')
        edge = parts[2].replace('Edge', '')

        if source not in nodes:
            nodes[source] = f"Node{source}"
        if target not in nodes:
            nodes[target] = f"Node{target}"

        edges.append((nodes[source], nodes[target]))

    return nodes, edges

def plot_graph_hierarchical(G, title, filename):
    pos = nx.nx_agraph.graphviz_layout(G, prog="dot")  # Hierarchical layout

    # Draw the graph
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_size=3000, node_color='lightblue', font_size=10, font_weight='bold', arrowsize=20)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, 'label'), font_color='red', font_size=8)
    
    plt.title(title)
    plt.savefig(filename, dpi=400)


def compare_graphs(G1, G2):
    # Check for graph isomorphism (structural similarity)
    GM = nx.isomorphism.GraphMatcher(G1, G2)
    is_isomorphic = GM.is_isomorphic()
    
    # Calculate graph edit distance
    try:
        graph_edit_dist = nx.graph_edit_distance(G1, G2)
    except nx.NetworkXError:
        graph_edit_dist = None  # Not supported for certain graph types
    
    # Compare centrality measures
    centrality_G1 = nx.degree_centrality(G1)
    centrality_G2 = nx.degree_centrality(G2)
    
    # Compare patterns (subgraph isomorphism)
    subgraph_matcher = nx.isomorphism.GraphMatcher(G2, G1)
    is_subgraph = subgraph_matcher.subgraph_is_isomorphic()

    return {
        "is_isomorphic": is_isomorphic,
        "graph_edit_distance": graph_edit_dist,
        "centrality_diff": sum(abs(centrality_G1.get(node, 0) - centrality_G2.get(node, 0)) for node in set(G1.nodes()).union(G2.nodes())),
        "is_subgraph": is_subgraph
    }

def build_graph(edges):
    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G

def analyze_graphs(structures, folder_save):

    # Initialize lists to store parsed graphs and their indices
    graphs = []
    
    # Process each structure
    for idx, structure in enumerate(structures):
        # Parse structure
        _, edges = parse_structure(structure)
        
        # Build graph
        G = build_graph(edges)
        graphs.append((idx, G))
        
        # Save structure to file
        structure_filename = os.path.join(folder_save, f'struc{idx+1}.txt')
        with open(structure_filename, 'w') as f:
            f.write(str(structure))
        
        # Visualize the graph
        graph_image_filename = os.path.join(folder_save, f'structure{idx+1}_hierarchical.png')
        plot_graph_hierarchical(G, f'Graph from Structure {idx+1}', graph_image_filename)

    # Compare all pairs of graphs
    num_structures = len(graphs)
    for i in range(num_structures):
        for j in range(i + 1, num_structures):
            idx_i, G_i = graphs[i]
            idx_j, G_j = graphs[j]

            # Compare graphs
            comparison_results = compare_graphs(G_i, G_j)

            # Output comparison results
            print(f"Comparison between Structure {idx_i+1} and Structure {idx_j+1}:")
            print("Are the graphs isomorphic (structurally identical)?", comparison_results["is_isomorphic"])
            print("Graph edit distance:", comparison_results["graph_edit_distance"])
            print("Difference in centrality measures:", comparison_results["centrality_diff"])
            print("Is structure1 a subgraph of structure2?", comparison_results["is_subgraph"])

            # Save comparison results to a file
            comparison_filename = os.path.join(folder_save, f'comparison_results_{idx_i+1}_{idx_j+1}.txt')
            with open(comparison_filename, 'w') as f:
                f.write(f"Comparison between Structure {idx_i+1} and Structure {idx_j+1}:\n")
                f.write("Are the graphs isomorphic (structurally identical)? {}\n".format(comparison_results["is_isomorphic"]))
                f.write("Graph edit distance: {}\n".format(comparison_results["graph_edit_distance"]))
                f.write("Difference in centrality measures: {}\n".format(comparison_results["centrality_diff"]))
                f.write("Is structure1 a subgraph of structure2? {}\n".format(comparison_results["is_subgraph"]))
