import re
import numpy as np
from qiskit import QuantumCircuit
from experiment_utils.graph_sampling import get_pathlengths
from experiment_utils.quantum_utils import to_stabilizer, to_string
from group_vqa.measure.measurement_circuit import MeasurementUnitary, GraphStateException

def getlim(epsilon: float, p: float):
    return int(np.floor(np.log(1-epsilon) / np.log(1-p)))

patt = re.compile(r'([IXYZ]+)\s*([\d\.e\+-]+)')

def getpaulilist(path: str):
    with open(path) as infile:
        paulis = [(np.array(list(i)[::-1]), float(j))
                  for i, j in patt.findall(infile.read())]
    return paulis

def galic_kernel(stab1: np.ndarray, 
                 stab2: np.ndarray,
                 limit: int,
                 pathlengths: np.ndarray,
                 mask_group: np.ndarray,
                 N: int):
    """Kernel for checking GALIC commutativity

    Args:
        stab1 (np.ndarray): Pauli stabilizer 1
        stab2 (np.ndarray): Pauli stabilizer 2
        limit (int): Maximum number of allowed CNOT gates
        pathlengths (np.ndarray): Array of all-pair shortest paths for
            problem qubits
        mask_group (np.ndarray): Mask of anticommuting qubits currently
            in group
        N (int): Number of 

    Returns:
        (bool, np.ndarray): Commutativity result, updated anti-commutation mask
    """
    symp_1 = stab1[:N] * stab2[N:]
    symp_2 = stab2[:N] * stab1[N:]
    mask = np.logical_xor(symp_1, symp_2)
    anticomm_mask = np.logical_or(mask, mask_group)
    anticomm_loc = anticomm_mask.nonzero()[0]
    N_anticomm = anticomm_mask.sum()
    N_pair_anticomm = mask.sum()
    if N_anticomm == 0:
        return 1, anticomm_mask
    D = np.max(pathlengths[np.ix_(anticomm_loc, anticomm_loc)])
    return ((3 * (D - 1) + 1) * N_anticomm * (N_anticomm - 1) / 2) <= limit and\
        N_pair_anticomm % 2 == 0, anticomm_mask
        
def hec_kernel(stab1: np.ndarray, 
               clique: list,
               graph: set,
               N: int):
    stabilizer_list = [(to_string(stab1), 1.0)]
    for stab2 in clique:
        string_other = to_string(stab2)
        symp_1 = stab1[:N] * stab2[N:]
        symp_2 = stab2[:N] * stab1[N:]
        mask = np.logical_xor(symp_1, symp_2)
        N_pair_anticomm = mask.sum()
        if N_pair_anticomm % 2 != 0:
            return (False,)
        stabilizer_list.append((string_other, 1))
    unitary = MeasurementUnitary(stabilizer_list)
    try:
        circuit, parity, rotation = unitary.construct(graph)    
    except GraphStateException:
        return (False,)
    return True, circuit, parity, rotation
    


def fc_kernel(stab1: np.ndarray, 
              stab2: np.ndarray,
              N: int):
    symp_1 = stab1[:N] * stab2[N:]
    symp_2 = stab2[:N] * stab1[N:]
    mask = np.logical_xor(symp_1, symp_2)
    N_pair_anticomm = mask.sum()
    return N_pair_anticomm % 2 == 0

def qwc_kernel(stab1: np.ndarray, 
              stab2: np.ndarray,
              N: int):
    symp_1 = stab1[:N] * stab2[N:]
    symp_2 = stab2[:N] * stab1[N:]
    mask = np.logical_xor(symp_1, symp_2)
    N_pair_anticomm = mask.sum()
    return N_pair_anticomm == 0
        
        
def galic_sorted_insertion(paulilist,
              epsilon: float,
              error: float,
              layout: list,
              graph: list,
              overlap: bool = True):
    tolerance = getlim(epsilon=epsilon, p=error)
    pauli_stabilizers = np.array([to_stabilizer(i) for i, _ in paulilist])
    coeffs = np.array([j for _, j in paulilist])
    cliques = []
    added = []
    distances = get_pathlengths(graph, layout)
    inds = np.abs(coeffs).argsort()[::-1]
    pauli_stabilizers = pauli_stabilizers[inds]
    coeffs = coeffs[inds]
    M = len(pauli_stabilizers)
    pauliset = np.arange(M)
    Nq = len(pauli_stabilizers[0]) // 2
    relations = []
    while (len(added) < M):
        clique = []
        added_new = set()
        mask = np.zeros(Nq)
        for i in (pauliset):
            commutes = True
            newmask = mask.copy()
            for other in clique:
                comm, tempmask = galic_kernel(pauli_stabilizers[i], 
                                              pauli_stabilizers[other], 
                                              tolerance,
                                              distances, 
                                              newmask, 
                                              Nq)
                if not comm:
                    commutes = False
                    break
                else:
                    newmask = tempmask.copy()
            if commutes:
                clique.append(i)
                added_new.add(i)
                added.append(i)
                mask = newmask.copy()
        if overlap:
            for i in added:
                newmask = mask.copy()
                if i in added_new:
                    break
                commutes = True
                for other in clique:
                    comm, tempmask = galic_kernel(pauli_stabilizers[i],
                                                  pauli_stabilizers[other],
                                        tolerance, distances, newmask, Nq)
                    if not comm:
                        commutes = False
                    else:
                        newmask = tempmask.copy()
                if commutes:
                    clique.append(i)
                    mask = newmask.copy()
        paulis_new = []
        for i in pauliset:
            if i not in added_new:
                paulis_new.append(i)
        pauliset = paulis_new
        cliques.append(clique)
        relations.append(
           mask.sum()
        )
    paulis = [[(to_string(pauli_stabilizers[i]), coeffs[i]) for i in j]
              for j in cliques]
    circuits = []
    rotations = []
    parities = []
    for pgroup in paulis:
        circ, parity, rotation = MeasurementUnitary(pgroup).construct()
        circuits.append(circ)
        rotations.append(rotation)
        parities.append(parity)
    return paulis, circuits, rotations, parities, relations

method_dict = dict(
    fc=fc_kernel,
    qwc=qwc_kernel
    )

def sorted_insertion(paulilist,
                     method='fc',
                     overlap: bool = True,
                     **kernel_kwargs):
    pauli_stabilizers = np.array([to_stabilizer(i) for i, _ in paulilist])
    coeffs = np.array([j for _, j in paulilist])
    cliques = []
    added = []
    if method not in method_dict:
        print(("Unrecognized commutativity relation {}" +
               ", valid options are {}").format(method, method_dict.keys()))
    kernel = method_dict[method]
    inds = np.abs(coeffs).argsort()[::-1]
    pauli_stabilizers = pauli_stabilizers[inds]
    coeffs = coeffs[inds]
    M = len(pauli_stabilizers)
    pauliset = np.arange(M)
    Nq = len(pauli_stabilizers[0]) // 2
    while (len(added) < M):
        clique = []
        added_new = set()
        for i in (pauliset):
            commutes = True
            for other in clique:
                comm = kernel(stab1=pauli_stabilizers[i], 
                              stab2=pauli_stabilizers[other], 
                              N=Nq,
                              **kernel_kwargs)
                if not comm:
                    commutes = False
            if commutes:
                clique.append(i)
                added_new.add(i)
                added.append(i)
        if overlap:
            for i in added:
                if i in added_new:
                    break
                commutes = True
                for other in clique:
                    comm = kernel(stab1=pauli_stabilizers[i], 
                                  stab2=pauli_stabilizers[other], 
                                  N=Nq,
                                  **kernel_kwargs)
                    if not comm:
                        commutes = False
                if commutes:
                    clique.append(i)
        paulis_new = []
        for i in pauliset:
            if i not in added_new:
                paulis_new.append(i)
        pauliset = paulis_new
        cliques.append(clique)
    paulis = [[(to_string(pauli_stabilizers[i]), coeffs[i]) for i in j]
              for j in cliques]
    circuits = []
    rotations = []
    parities = []
    for pgroup in paulis:
        circ, parity, rotation = MeasurementUnitary(pgroup).construct()
        circuits.append(circ)
        rotations.append(rotation)
        parities.append(parity)
    return paulis, circuits, rotations, parities

def hec_sorted_insertion(paulilist,
              coupling_graph):
    pauli_stabilizers = np.array([to_stabilizer(i) for i, _ in paulilist])
    coeffs = np.array([j for _, j in paulilist])
    cliques = []
    added = []
    inds = np.abs(coeffs).argsort()[::-1]
    pauli_stabilizers = pauli_stabilizers[inds]
    coeffs = coeffs[inds]
    M = len(pauli_stabilizers)
    N = len(paulilist[0][0])
    pauliset = np.arange(M)
    Nq = len(pauli_stabilizers[0]) // 2
    circuits = []
    rotations = []
    parities = []
    while (len(added) < M):
        clique = []
        added_new = set()
        circuit = None
        rotation = None
        parity = None
        for i in (pauliset):
            commutes = True
            
            stab_clique = [pauli_stabilizers[j] for j in clique]
            comm = hec_kernel(pauli_stabilizers[i], 
                              stab_clique, 
                              coupling_graph, 
                              N)
            if not comm[0]:
                commutes = False
            if commutes:
                clique.append(i)
                added_new.add(i)
                added.append(i)
                circuit = comm[1]
                parity = comm[2]
                rotation = comm[3]
        paulis_new = []
        for i in pauliset:
            if i not in added_new:
                paulis_new.append(i)
        pauliset = paulis_new
        cliques.append(clique)
        circuits.append(circuit)
        rotations.append(rotation)
        parities.append(parity)
    paulis = [[(to_string(pauli_stabilizers[i]), coeffs[i]) for i in j]
              for j in cliques]
    circuits = []
    rotations = []
    parities = []
    for pgroup in paulis:
        circ, parity, rotation = MeasurementUnitary(pgroup).construct()
        circuits.append(circ)
        rotations.append(rotation)
        parities.append(parity)
    return paulis, circuits, rotations, parities
