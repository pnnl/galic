from qiskit_aer import AerSimulator
import networkx as nx
import numpy as np
from qiskit import transpile
from qiskit import qasm2
from qiskit.transpiler import CouplingMap
from qiskit_aer.noise import (NoiseModel,
                              depolarizing_error,
                              thermal_relaxation_error,
                              ReadoutError)
from qiskit.circuit.library import Permutation
from group_vqa.grouping.grouping import galic_sorted_insertion
from qiskit.quantum_info import SparsePauliOp, Statevector, DensityMatrix
from tqdm import tqdm
from qiskit import QuantumCircuit
import pickle
import pandas as pd


with open(
     'experiments/optimized/' +
     'optimized_h6_jw_1.0_hex_-8.97639774.qasm') as qfile:
    ansatz = qasm2.loads(qfile.read())
ident = ansatz.num_qubits * 'I'
with open('experiments/optimized/pauli_h6_jw_1.0_hex.pkl', 'rb') as qfile:
    qb_problem_op = SparsePauliOp.from_list(pickle.loads(qfile.read()))
    qb_problem_orig = qb_problem_op.to_list()
n_qubits = qb_problem_op.num_qubits

connectivity = np.arange(2, 2 * n_qubits)
noise_levels = np.logspace(-2, np.log10(1e-4), 20)
# random_init = np.random.uniform(-2*np.pi, 2 * np.pi, circ.num_parameters)
# circ = circ.assign_parameters(random_init)
model = NoiseModel()
base = {
        'T1': 259.71e3,
        'T2': 182.32e3,
        '1QErr': 2.129e-4,
        '2QErr': 7.573e-3,
        'meas1_prep_0': 1.16e-2,
        'meas0_prep_1': 1.44e-2,
        '1q_gate_time': 533.333,
        '2q_gate_time': 533.333
    }
ansatz.remove_final_measurements()
sv = Statevector(np.zeros(1 << ansatz.num_qubits))
sv.data[0] = 1
sv = sv.evolve(ansatz)


def variance(oplist, sv):
    pauli_ops = SparsePauliOp.from_list(oplist)
    return (sv.expectation_value(pauli_ops @ pauli_ops) - 
            sv.expectation_value(pauli_ops)**2).real


def run_experiment(
                   sv: Statevector,
                   oplist: list,
                   ansatz: QuantumCircuit,
                   factor: float,
                   connectivity: int,
                   epsilon: float):
    value = np.zeros(1 << ansatz.num_qubits)
    value[0] = 1
    # sv = Statevector(value).evolve(circ.assign_parameters(random_init))
    # sv = random_statevector(dims=1<<ansatz.num_qubits, seed=seed)
    opdict = dict(oplist)
    constant = 0

    if 'I' * sv.num_qubits in opdict:
        constant = opdict['I' * sv.num_qubits].real
    oplist = list(filter(lambda x: x[0] != 'I' * sv.num_qubits, 
                         oplist))
    thermal_factor = np.log(factor)
    new_params = base.copy()
    if factor > 1:
        new_params['T1'] *= thermal_factor
        new_params['T2'] *= thermal_factor
    new_params['1QErr'] /= factor
    new_params['2QErr'] /= factor
    new_params['meas1_prep_0'] /= factor
    new_params['meas0_prep_1'] /= factor

    terr = thermal_relaxation_error(t1=new_params['T1'], 
                                    t2=new_params['T2'], 
                                    time=new_params['1q_gate_time'])
    depol1 = depolarizing_error(new_params['1QErr'], num_qubits=1
                                ).compose(terr)
    depol2 = depolarizing_error(new_params['2QErr'], num_qubits=2
                                ).compose(terr)
    readout_error = ReadoutError([
        [1-new_params['meas1_prep_0'], new_params['meas1_prep_0']], 
        [new_params['meas0_prep_1'], 1-new_params['meas0_prep_1']]])
    model = NoiseModel()
    model.add_all_qubit_quantum_error(depol1, instructions=['x',  'sx'])
    model.add_all_qubit_quantum_error(depol2, instructions=['ecr'])
    model.add_all_qubit_readout_error(readout_error)
    noise_sim = AerSimulator(device='CPU',
                             method='density_matrix',
                             noise_model=model
                             )
    if connectivity > 2 and connectivity < qb_problem_op.num_qubits - 1:
        edges = list(nx.random_regular_graph(n=qb_problem_op.num_qubits, 
                                    d=connectivity).edges())
    elif connectivity == 2: 
        edges = [(i, (i + 1) % qb_problem_op.num_qubits) 
                 for i in range(qb_problem_op.num_qubits)]
        # ring_graph = nx.random_regular_graph(n=12, d=11)
    else:
        edges = list(nx.complete_graph(n=qb_problem_op.num_qubits).edges())
    cmap = CouplingMap(edges)
    t_ansatz = transpile(ansatz,
                         coupling_map=cmap,
                         basis_gates=[
                            'x', 'sx', 'ecr', 'rz'])
    indices = t_ansatz.layout.final_index_layout()
    # plt.show()
    # breakpoint()
    (partitions,
     circuits,
     rotations,
     parities,
     _) = galic_sorted_insertion(
        oplist,
        epsilon,
        new_params['2QErr'],
        indices,
        edges,
        False)
    coeff_sums = np.sqrt([variance(p, sv) for p in partitions])
    coeff_norm = coeff_sums / coeff_sums.sum()
    data = dict(
        expvals=[],
        partition=[],
        # expvals_sq=[],
        true_expvals=[],
        true_expvals_sq=[],
        alloc=[],
        n_paulis=[],
        constant=[],
        degree=[],
        n2q=[],
        depth=[],
        error_reduction=[],
        ansatz_depth=[],
        ansatz_n2q=[],
        var=[],
        npart=[])
    eval1 = 0
    eval2 = 0
    
    ansatz_depth = t_ansatz.depth()
    t_ansatz_n2q = t_ansatz.count_ops()['ecr']
    t_ansatz.save_density_matrix()
    pop1 = Permutation(ansatz.num_qubits, indices)
    noise_ansatz = noise_sim.run(t_ansatz).result()
    
    
    dm_ansatz_base = noise_ansatz.results[0].data.density_matrix
    # dm_ansatz_base = noise_ansatz.get_statevector()
    dm_ansatz = dm_ansatz_base.evolve(pop1)
    init_circ = QuantumCircuit(ansatz.num_qubits)
    # init_circ.set_statevector(dm_ansatz)
    init_circ.set_density_matrix(dm_ansatz)
    ansatz_depth = t_ansatz.depth()
    t_ansatz_n2q = t_ansatz.count_ops()['ecr']
    for ind, (part, mcirc, rotation, parity, alloc) in tqdm(
        enumerate(zip(partitions,
                      circuits,
                      rotations,
                      parities, coeff_norm)),
            total=len(circuits),
            disable=True):
        mcirc.remove_final_measurements()
        svcomp = sv.evolve(mcirc)
        diagonal_op = SparsePauliOp.from_list(
            [(rotation[i], 
              j * (-1 if p else 1)) 
             for (i, j), p in zip(part, parity)])
        expect = svcomp.expectation_value(diagonal_op)
        eval1 += expect
        expect_sq = svcomp.expectation_value(diagonal_op @ diagonal_op)
        eval2 += np.sqrt(expect_sq - expect**2)
        tmcirc = transpile(mcirc, 
                           coupling_map=cmap,
                           optimization_level=0,
                           initial_layout=np.arange(mcirc.num_qubits),
                           layout_method='trivial',
                           basis_gates=[
                               'x', 'sx', 'ecr', 'rz'])
        tmcirc = init_circ.compose(mcirc)
        tmcirc.save_density_matrix()
        noise_res = noise_sim.run(tmcirc).result()
        n_2q = tmcirc.count_ops().get('ecr')
        depth = tmcirc.depth()
        
        tmcirc.remove_final_measurements()
        n_2q = 0
        ops = tmcirc.count_ops()
        if 'ecr' in ops:
            n_2q = tmcirc.count_ops()['ecr']
    
        dm: DensityMatrix
        dm = noise_res.results[0].data.density_matrix

        opmat = diagonal_op.to_matrix()
        exp1 = (opmat @ dm.data)
        exp1 = dm.expectation_value(diagonal_op)

        
        data['expvals'].append(exp1)
        
        data['true_expvals'].append(expect)
        data['true_expvals_sq'].append(expect_sq)
        data['var'].append(expect_sq - expect**2)
        data['alloc'].append(alloc)
        data['partition'].append(ind)
        data['n_paulis'].append(len(part))
        data['constant'].append(constant)
        data['degree'].append(connectivity)
        data['error_reduction'].append(factor)
        data['depth'].append(depth)
        data['n2q'].append(n_2q)
        data['ansatz_depth'].append(ansatz_depth)
        data['ansatz_n2q'].append(t_ansatz_n2q)
        data['npart'].append(len(partitions))
    print(eval1, eval2**2, len(partitions), new_params['2QErr'])
    return pd.DataFrame.from_dict(data)


output = '../data/topology_H6_qubit_bias_fermionic.csv'
dflist = []
for conn in range(2, sv.num_qubits, 1):
    for factor in [1]:
            
        result = run_experiment(sv,
                                qb_problem_orig,
                                ansatz,
                                factor,
                                conn,
                                1e-2)