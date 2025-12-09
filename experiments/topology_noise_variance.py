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
from qiskit.quantum_info import (SparsePauliOp,
                                 Statevector,
                                 DensityMatrix,
                                 random_statevector)
from tqdm import tqdm
from qiskit import QuantumCircuit
from bias_test import molecule_map
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock
import pickle
import pandas as pd
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver


driver = PySCFDriver.from_molecule(molecule_map['h6'])
problem = driver.run()


connectivity = np.arange(2, 2 * problem.num_spatial_orbitals)
noise_levels = np.logspace(-2, np.log10(1e-4), 20)
n_qubits = 2 * problem.num_spatial_orbitals
mapper = JordanWignerMapper()
init = HartreeFock(num_spatial_orbitals=problem.num_spatial_orbitals,
                   num_particles=problem.num_particles,
                   qubit_mapper=mapper)
with open('optimized/pauli_h6_jw_1.0_hex.pkl', 'rb') as qfile:
    qb_problem_op = SparsePauliOp.from_list(pickle.loads(qfile.read()))
    qb_problem_orig = qb_problem_op.to_list()

model = NoiseModel()
base = {
    'T1': 206.98e3,
    'T2': 87.98e3,
    '1QErr': 3.231e-4,
    '2QErr': 1.154e-2,
    'meas1_prep_0': 1.75e-2,
    'meas0_prep_1': 1.75e-2,
}

oplist = mapper.map(problem.second_q_ops()[0]).to_list()

def run_experiment(
                   oplist: list,
                   factor: float,
                   connectivity: int,
                   epsilon: float,
                   seed: int):
    N = len(oplist[0][0])
    np.random.seed(seed)
    sv = random_statevector(dims=1 << N, seed=seed)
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
                                    time=660)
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
    ideal_sim = AerSimulator(device="CPU", 
                             method='statevector')
    noise_sim = AerSimulator(device='CPU',
                             method='density_matrix',
                             noise_model=model)
    if connectivity > 2 and connectivity < sv.num_qubits - 1:
        edges = list(nx.random_regular_graph(n=sv.num_qubits, 
                                    d=connectivity, 
                                    seed=seed).edges())
    elif connectivity == 2: 
        edges = [(i, (i + 1) % sv.num_qubits) 
                 for i in range(sv.num_qubits)]
        # ring_graph = nx.random_regular_graph(n=12, d=11)
    else:
        edges = list(nx.complete_graph(n=sv.num_qubits).edges())
    
    (partitions, 
     circuits, 
     rotations, 
     parities, 
     _) = galic_sorted_insertion(
        oplist,
        epsilon,
        new_params['2QErr'],
        np.arange(sv.num_qubits).astype(int),
        edges,
        False)
    cmap = CouplingMap(edges)
    coeff_sums = np.array([sum([j**2 for _, j in p]) for p in partitions])
    shot_allocation = coeff_sums / coeff_sums.sum()
    denoms = {}
    for i, part in enumerate(partitions):
        for pauli, coeff in part:
            if pauli not in denoms:
                denoms[pauli] = 0
            denoms[pauli] += shot_allocation[i].real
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
        var=[],
        seed=[],
        npart= [])
    eval1 = 0
    eval2 = 0
    for ind, (part, mcirc, rotation, parity, alloc) in tqdm(
        enumerate(zip(partitions,
            circuits,
            rotations,
            parities, shot_allocation)),
        total=len(circuits),
        disable=True):
        mcirc.remove_final_measurements()
        sv_copy = sv.evolve(mcirc)
        diagonal_op = SparsePauliOp.from_list(
            [(rotation[i], 
              j * (-1 if p else 1) * alloc / denoms[i]) 
             for (i, j), p in zip(part, parity)])
        mmap = np.zeros(mcirc.num_qubits).astype(int)
        expect = sv_copy.expectation_value(diagonal_op)
        eval1 += expect
        expect_sq = sv_copy.expectation_value(diagonal_op @ diagonal_op)
        eval2 += np.sqrt(expect_sq - expect**2)
        tmcirc = transpile(mcirc,
                           coupling_map=cmap,
                           optimization_level=0,
                           initial_layout=np.arange(mcirc.num_qubits),
                           layout_method='trivial',
                           basis_gates=[
                               'x', 'sx', 'ecr', 'rz'])
        n_2q = tmcirc.count_ops().get('ecr')
        depth = tmcirc.depth()
        
        # for i, j in part:
        #     data[i] += alloc / denoms[i]
        diagonal_op = SparsePauliOp.from_list(
            [(rotation[i], 
              j * (-1 if p else 1) * alloc / denoms[i]) 
             for (i, j), p in zip(part, parity)])
        mmap = np.zeros(mcirc.num_qubits).astype(int)
        
        for i in tmcirc:
            if i.operation.name == 'measure':
                mmap[i.clbits[0]._index] = i.qubits[0]._index
        tmcirc.remove_final_measurements()
        circset1 = QuantumCircuit(tmcirc.num_qubits)
        circset2 = QuantumCircuit(tmcirc.num_qubits)
        n_2q = 0
        ops = tmcirc.count_ops()
        if 'ecr' in ops:
            n_2q = tmcirc.count_ops()['ecr']
        pop = transpile(
            Permutation(mcirc.num_qubits, np.argsort(mmap)),
            optimization_level=0,
            basis_gates=['x', 'sx', 'ecr', 'rz'])
        circset2.set_statevector(sv)
        mcirc_sv = circset2.compose(mcirc)
        mcirc_sv.remove_final_measurements()
        mcirc_sv.save_statevector()
        
        
        circset1.set_statevector(sv)
        tmcirc = circset1.compose(tmcirc).compose(pop)
        tmcirc.save_density_matrix()
        res = noise_sim.run(tmcirc).result()
        res2 = ideal_sim.run(mcirc_sv).result()
        svcomp = res2.get_statevector()
        dm: DensityMatrix
        dm = res.results[0].data.density_matrix
        dm = dm.evolve(pop.inverse())
        # fidelity = state_fidelity(dm, svcomp)
        svdata = svcomp.data
        # for (op, _), dop in zip(part, diagonal_op):
        opmat = diagonal_op.to_matrix()
        exp1 = (opmat @ dm.data)
        # exp2 = (opmat @ exp1).trace().real
        exp1 = exp1.trace().real
        
        # true_val = svcomp.expectation_value(diagonal_op)#svdata.dot(opmat.dot(svdata.conj())).real
        
        data['expvals'].append(exp1)
        # data['expvals_sq'].append(exp2)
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
        data['npart'].append(len(partitions))
        data['seed'].append(seed)
    print(eval1, eval2**2, len(partitions), new_params['2QErr'])
    return pd.DataFrame.from_dict(data)
        
output = '/home/mburns13/Documents/writing/QST-HybridGrouping24/data/topology_H6_fully_randomized_test_bias.csv'
dflist = []
for conn in tqdm(range(2, sv.num_qubits, 1)):
    # pass
    for factor in np.logspace(1, 3, 15):
        for seed in range(10):
            
            result = run_experiment(sv,
                                    oplist,
                                    circ, 
                                    factor, 
                                    conn, 
                                    1e-2, 
                                    seed, 
                                    True)
            dflist.append(result)
    df = pd.concat(dflist)
    df.to_csv(output, index=False)
        
    
        