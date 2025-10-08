import pickle
import numpy as np
from scipy.spatial.distance import cosine
from scipy.optimize import linear_sum_assignment
import networkx as nx
import re

with open("bert_embeddings.pkl", "rb") as f:
    embeddings_dict = pickle.load(f)


def get_embeddings(graph_id):
    data = embeddings_dict[graph_id]
    embeddings = data['embeddings']
    structure = data['sub_structure_str']
    return embeddings, structure

def parse_structure(structure_str):

    import re
    items = re.findall(r'\[([^]]+)\]', structure_str)

    parsed_items = []
    nodes = set() 
    edges = []

    for item in items:
        parts = [x.strip() for x in item.split(',')]
        if len(parts) == 3:  
            node1, node2, edge = parts
            edges.append(('edge', node1, node2, edge))
            nodes.add(node1)  
            nodes.add(node2)
        else:
            raise ValueError(f"Invalid format in structure_str: {item}")

 
    for node in nodes:
        parsed_items.append(('node', node))


    parsed_items.extend(edges)
    #print(parsed_items)
    return parsed_items

def build_graph(structure_str, embeddings):

    G = nx.Graph()
    parsed_items = parse_structure(structure_str)
    
    for item in parsed_items:
        if item[0] == 'edge': 
            node1, node2, edge = item[1], item[2], item[3]
            if edge in embeddings:  
                G.add_edge(node1, node2, embedding=embeddings[edge])  
            else:
                raise KeyError(f"Edge '{edge}' not found in embeddings.")
        elif item[0] == 'node':  
            node = item[1]
            if node in embeddings:  
                #print(f"Adding Node: {node}")
                G.add_node(node, embedding=embeddings[node])  
            else:
                raise KeyError(f"Node '{node}' not found in embeddings.")
    
    return G


def average_cosine_similarity(embedding, embeddings_list):
    similarities = [1 - cosine(embedding, emb) for emb in embeddings_list]
    return np.mean(similarities)


class HausdorffEditDistance:
    def __init__(self):
        pass

    def node_deletion(self, G, node):

        node_embedding = G.nodes[node]['embedding']
        other_embeddings = [G.nodes[n]['embedding'] for n in G.nodes if n != node]
        return 1 - average_cosine_similarity(node_embedding, other_embeddings)

    def node_insertion(self, G, node):

        node_embedding = G.nodes[node]['embedding']
        other_embeddings = [G.nodes[n]['embedding'] for n in G.nodes]
        return 1 - average_cosine_similarity(node_embedding, other_embeddings)

    def node_substitution(self, G1, G2, node1, node2):

        embedding1 = G1.nodes[node1]['embedding']
        embedding2 = G2.nodes[node2]['embedding']
        return 1 - (1 - cosine(embedding1, embedding2))

    def edge_deletion(self, G, edge):

        edge_embedding = G.edges[edge]['embedding']
        other_embeddings = [G.edges[e]['embedding'] for e in G.edges if e != edge]
        return 1 - average_cosine_similarity(edge_embedding, other_embeddings)

    def edge_insertion(self, G, edge):

        edge_embedding = G.edges[edge]['embedding']
        other_embeddings = [G.edges[e]['embedding'] for e in G.edges]
        return 1 - average_cosine_similarity(edge_embedding, other_embeddings)

    def edge_substitution(self, G1, G2, edge1, edge2):

        embedding1 = G1.edges[edge1]['embedding']
        embedding2 = G2.edges[edge2]['embedding']
        return 1 - (1 - cosine(embedding1, embedding2))

    def ged(self, G1, G2):
        nodes1 = list(G1.nodes)
        nodes2 = list(G2.nodes)
        edges1 = list(G1.edges)
        edges2 = list(G2.edges)

        node_cost_matrix = np.zeros((len(nodes1), len(nodes2)))
        for i, node1 in enumerate(nodes1):
            for j, node2 in enumerate(nodes2):
                node_cost_matrix[i, j] = self.node_substitution(G1, G2, node1, node2)


        edge_cost_matrix = np.zeros((len(edges1), len(edges2)))
        for i, edge1 in enumerate(edges1):
            for j, edge2 in enumerate(edges2):
                edge_cost_matrix[i, j] = self.edge_substitution(G1, G2, edge1, edge2)

        row_ind, col_ind = linear_sum_assignment(node_cost_matrix)
        node_cost = node_cost_matrix[row_ind, col_ind].sum()

        row_ind, col_ind = linear_sum_assignment(edge_cost_matrix)
        edge_cost = edge_cost_matrix[row_ind, col_ind].sum()

        delete_cost = sum(self.node_deletion(G1, node) for node in nodes1) + \
                      sum(self.edge_deletion(G1, edge) for edge in edges1)
        insert_cost = sum(self.node_insertion(G2, node) for node in nodes2) + \
                      sum(self.edge_insertion(G2, edge) for edge in edges2)

        total_cost = node_cost + edge_cost + delete_cost + insert_cost

        similarity = 1 / (1 + total_cost)
        return similarity

def main():
    id1 = '1_8'
    id2 = '1_6'
    embeddings1, structure1 = get_embeddings(id1)
    embeddings2, structure2 = get_embeddings(id2)
    #print(embeddings1.keys())
    #print(structure1)

    G1 = build_graph(structure1, embeddings1)
    G2 = build_graph(structure2, embeddings2)

    hed = HausdorffEditDistance()
    similarity = hed.ged(G1, G2)
    print(f"Similarity Score between {id1} and {id2}: {similarity:}")
if __name__ == "__main__":
    main()