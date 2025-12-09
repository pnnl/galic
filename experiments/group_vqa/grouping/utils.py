import networkx as nx
import ujson as json
import numpy as np
from qiskit.converters import dag_to_circuit, circuit_to_dag
from collections import OrderedDict
from qiskit.circuit import QuantumCircuit


"""Key Idea: Construct a multigraph which has one class of edges which represent GCommutativity and one that represents QWCommutivity"""

def noncommute(p1, p2):
    if p1 == 'I' or p2 == 'I':
        return False
    return p1 != p2
noncommute = np.vectorize(noncommute)

def QWC(s1, s2):
    return not noncommute(s1, s2).any()

def commute_with_group(group, new_term):
    for g in group:
        if noncommute(g, new_term):
            return False
    return True

def GC(s1, s2):
    if type(s1 == str):
        s1 = np.array(list(s1))
    if type(s2 == str):
        s2 = np.array(list(s2))
    return (noncommute(s1, s2).sum() % 2 == 0)

def CommRel(s1, s2):
    if type(s1) == str:
        s1 = np.array([i for i in s1])
    if type(s2) == str:
        s2 = np.array([i for i in s2])
    comm_relation = noncommute(s1, s2)
    return not comm_relation.any(), (comm_relation.sum() % 2 == 0)

def get_string(nqubits, hamiltonian):
    result = []
    for op, coeff in hamiltonian['terms'].items():
        pauli = np.zeros(nqubits)
        for pos, p in op:
            pauli[pos] = p
        result.append((pauli, coeff))
    return result


def remove_idle_qwires(circ: QuantumCircuit) -> QuantumCircuit:
    """Remove idle qubits from the circuit

    Args:
        circ (QuantumCircuit): Circuit with (potentially) unused qubits

    Returns:
        QuantumCircuit: Same circuit with idle qubits removed
    """
    dag = circuit_to_dag(circ)
    idle_wires = list(dag.idle_wires())
    for w in idle_wires:
        dag._remove_idle_wire(w)
        dag.qubits.remove(w)
    dag.qregs = OrderedDict()
    return dag_to_circuit(dag)


def get_graphs(n_qubits: int, qubit_hamiltonian):
    pauli_strings = get_string(n_qubits, qubit_hamiltonian.__dict__)
    qwc_commutation_edges = []
    gc_commutation_edges = []
    for u, p1 in enumerate(pauli_strings):
        for index, p2 in enumerate(pauli_strings[u+1:]):
            v = index + u + 1
            qwc, gc = CommRel(p1[0], p2[0])
            if qwc:
                qwc_commutation_edges.append((u, v))
                assert(gc)
            if gc:
                gc_commutation_edges.append((u, v))
    G_GC = nx.Graph()
    G_QWC = nx.Graph()
    G_GC.add_edges_from(gc_commutation_edges, key='GC', label='GC', color='blue')
    G_QWC.add_edges_from(qwc_commutation_edges, key='QWC', label='QWC', color='red')
    return G_GC, G_QWC


def read_hamiltonian_json(path: str):
    """Read Pauli String Hamiltonian from file
    """
    with open(path) as infile:
        result = json.loads(infile.read())
    result = [(np.array([i for i in u]), float(complex(v).real)) for u, v in result.items()]
    return result

def read_hamiltonian_grouped(path: str):
    with open(path, 'r') as fin:
        all_data = fin.read()
        all_data = all_data.rstrip()
    
    all_data_lines = all_data.split('\n')
    all_data_lines = [eval(lines) for lines in all_data_lines]
    return all_data_lines

def make_stabilizer_matrix(pauli_strings: np.array):
    N = len(pauli_strings[0])
    stab_mat = np.zeros((len(pauli_strings), 2 * N))
    for i, term in enumerate(pauli_strings):
        for j, op in enumerate(term):
            if op == 'I':
                continue
            if op == 'X':
                stab_mat[i][N - 1 - j + N] = 1
                continue
            if op == 'Z':
                stab_mat[i][N - 1 - j] = 1
                continue
            if op == 'Y':
                stab_mat[i][N - 1 - j + N] = 1
                stab_mat[i][N - 1 - j] = 1
                continue
            assert(False)
    return stab_mat.T