import numpy as np
from qiskit.quantum_info import (Statevector,
                                 DensityMatrix,
                                 partial_trace,
                                 state_fidelity)
from qiskit.circuit.library import Permutation



def to_string(stabilizer: np.array):
    N = len(stabilizer) // 2
    result = ""
    # revstab = stabilizer[::-1]
    for z, x in zip(stabilizer[0:N][::-1], stabilizer[N:][::-1]):
        if x == 0 and z == 1:
            result += "Z"
        elif x == 1 and z == 0:
            result += "X"
        elif z == 1 and x == 1:
            result += "Y"
        else:
            result += "I"
    return result


def to_stabilizer(pstring: str):
    return np.array([1 if p == "Z" or p == "Y" else 0 for p in pstring[::-1]] + 
                 [1 if p == "X" or p == "Y" else 0 for p in pstring[::-1]])

def expand_sv(sv: Statevector,
              active_qubits,
              inactive_qubits):
    if len(inactive_qubits) != 0:
        print(len(inactive_qubits))
        for i in range(0, len(inactive_qubits), 2):
            new_data = Statevector(np.zeros(1 << len(inactive_qubits[i: i+2])))
            new_data.data[0] = 1
            sv = sv.expand(new_data)
    qb_order = np.argsort(inactive_qubits + active_qubits)

    return sv # .evolve(perm1)


def contract_dm(dm: np.ndarray,
                active_qubits,
                inactive_qubits):
    red_dm = DensityMatrix(dm)
    if len(inactive_qubits) > 0:
        inactive_order = np.sort(inactive_qubits)
        for i in range(0, len(inactive_qubits), 2):
            red_dm = partial_trace(red_dm, 
                                   list(inactive_order[i: i+2]))
            inactive_order -= len(inactive_order[i:i+2])
    qb_map = np.argsort(active_qubits)
    perm = Permutation(len(active_qubits), 
                                qb_map)
    return red_dm.evolve(perm.inverse())