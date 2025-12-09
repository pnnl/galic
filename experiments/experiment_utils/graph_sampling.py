import networkx as nx
import numpy as np
from heapq import heapify, heappush, heappop
from qiskit import QuantumCircuit
from group_vqa.grouping.utils import remove_idle_qwires
import igraph as ig

def get_pathlengths(edgelist: list, layout):
    # qcirc = remove_idle_qwires(qcirc)
    G = ig.Graph()
    N = np.max(edgelist)
    G.add_vertices(range(N+1))
    G.add_edges(edgelist)
    pathlengths = np.array(G.distances(layout, layout))
    return pathlengths

def get_snowball_sample(G: nx.Graph, 
                        nodes: int,
                        samples: int,
                        degree_sorted=True):
    result = []
    nodelist = list(G.nodes())
    degree = np.array([i for _, i in G.degree()])
    if not degree_sorted:
        order = np.random.choice(nodelist, size=samples, replace=True)
    else:
        order = sorted(nodelist, key=lambda x: degree[x], reverse=True)
    degree = np.array([i for _, i in G.degree()])
    degmax = degree.max()
    for starting_node in order:
        nodestack = []
        heapify(nodestack)
        heappush(nodestack, (0, starting_node))
        new_nodeset = set()
        while len(new_nodeset) < nodes:
            qnode = heappop(nodestack)[1]
            neighbors = list(filter(lambda x: x not in new_nodeset, 
                               G.neighbors(qnode)))
            neighbor_scores = []
            for n in neighbors:
                score = 0
                for v in new_nodeset:
                    if G.has_edge(n, v):
                        score += 1
                heappush(nodestack, (score * degmax + degree[n], n))
            new_nodeset.add(qnode)
        SG = G.subgraph(new_nodeset).copy()
        assert(nx.is_connected(SG))
        result.append((SG, tuple(new_nodeset)))
    return result