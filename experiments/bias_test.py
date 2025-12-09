from group_vqa.grouping.grouping import sorted_insertion, galic_sorted_insertion, hec_sorted_insertion
from group_vqa.grouping.utils import remove_idle_qwires
from group_vqa.measure.measurement_circuit import MeasurementUnitary
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.formats import MoleculeInfo
from qiskit_nature.second_q.mappers import JordanWignerMapper, BravyiKitaevMapper, ParityMapper
from tqdm import tqdm
import pandas as pd
from qiskit.quantum_info import Statevector, DensityMatrix, SparsePauliOp
from qiskit.transpiler import CouplingMap
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver
from qiskit.quantum_info import state_fidelity
from experiment_utils.graph_sampling import get_snowball_sample
import networkx as nx
import numpy as np
import igraph as ig
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error, ReadoutError, depolarizing_error
from qiskit import transpile, QuantumCircuit
import igraph as ig
from qiskit.circuit.library import Permutation
from qiskit_aer import AerSimulator
import torch
# cmap = CouplingMap.from_heavy_square()
# from 
molecule_map = {
    "lih": MoleculeInfo (
        symbols=['Li', 'H'],
        coords=[(.0, .0, .0), (1.0, .0, .0)]
    ),
    "beh2": MoleculeInfo (
        symbols=['H', 'Be', 'H'],
        coords=[(-1.0, .0, .0), (0.0, .0, .0), (1.0, .0, .0)]
    ),
    "h4": MoleculeInfo (
        symbols=['H', 'H', 'H', 'H'],
        coords=[(0, .0, .0),  # tetrahedral geometry with bond length of 1 Å
                (1.0, 0, .0), 
                (0.5, -np.sqrt(0.75), 0), 
                (0.5, -1/(2 * np.sqrt(3)), np.sqrt(2/3))]
    ),
    "h6": MoleculeInfo (
        symbols=['H', 'H', 'H', 'H', 'H', 'H'],
        coords=[(0, .0, .0),  # regular hexagon geometry with bond length of 1 Å
                (1,0, 0), 
                (-0.5, np.sqrt(3)/2, 0), 
                (1.5, np.sqrt(3)/2, 0), 
                (1, np.sqrt(3), 0), 
                (0, np.sqrt(3), 0)]
    ),
    "h2o": MoleculeInfo (
        symbols=['O', 'H', 'H'],
        coords=[(0, .0, .0),  # tetrahedral geometry with bond length of 1 Å
                (-np.sin(np.pi * 37.5/180), 
                 -np.cos(np.pi * 37.5/180), 
                 0), 
                (np.sin(np.pi * 37.5/180), 
                 -np.cos(np.pi * 37.5/180), 
                 0)]
    )
}

device_map = {
    'ibmq_torino': {
        'T1': 160.5e3,
        'T2': 122.41e3,
        '1QErr': 3.453e-4,
        '2QErr': 3.276e-3,
        'meas1_prep_0': 1.174e-2,
        'meas0_prep_1': 2.06e-2,
        '1q_gate_time': 68,
        '2q_gate_time': 68
    },
    'ibmq_nazca': {
        'T1': 206.98e3,
        'T2': 87.98e3,
        '1QErr': 3.231e-4,
        '2QErr': 1.154e-2,
        'meas1_prep_0': 2.66e-2,
        'meas0_prep_1': 2.8e-2,
        '1q_gate_time': 660,
        '2q_gate_time': 660
    },
    'ibmq_sherbrooke': {
        'T1': 259.71e3,
        'T2': 182.32e3,
        '1QErr': 2.129e-4,
        '2QErr': 7.573e-3,
        'meas1_prep_0': 1.16e-2,
        'meas0_prep_1': 1.44e-2,
        '1q_gate_time': 533.333,
        '2q_gate_time': 533.333
    },
    'ionq_aria1': {
        'T1': 100e9,
        'T2': 1e9,
        '1QErr': 0.060e-2,
        '2QErr': 8.570e-2,
        'meas1_prep_0': 0.0052,
        'meas0_prep_1': 0.0052,
        '1q_gate_time': 135e3,
        '2q_gate_time': 600e3
    },
    'ionq_harmony': {
        'T1': 10000e9,
        'T2': .2e9,
        '1QErr': 0.23e-2,
        '2QErr': 2.26e-2,
        'meas1_prep_0': 0.007,
        'meas0_prep_1': 0.007,
        '1q_gate_time': 10e3,
        '2q_gate_time': 200e3
    },
    'ionq_forte': {
        'T1': 100e9,
        'T2': 1e9,
        '1QErr': 0.020e-2,
        '2QErr': 1.0e-2,
        'meas1_prep_0': 0.0002,
        'meas0_prep_1': 0.0002,
        '1q_gate_time': 130e3,
        '2q_gate_time': 970e3
    },
    'ideal': {
        'T1': 100e12,
        'T2': 100e12,
        '1QErr': 0,
        '2QErr': 0,
        'meas1_prep_0': 0,
        'meas0_prep_1': 0,
        '1q_gate_time': 1,
        '2q_gate_time': 1
    }
}
def get_noise_model(name: str):
    model = NoiseModel()
    if name == 'ideal':
        return model
    model_params = device_map[name.lower()]
    # terr = thermal_relaxation_error(t1=model_params['T1'], 
    #                                 t2=model_params['T2'], 
    #                                 time=mo)
    depol1 = depolarizing_error(model_params['1QErr'], num_qubits=1).compose(thermal_relaxation_error(t1=model_params['T1'], 
                                    t2=model_params['T2'], 
                                    time=model_params['1q_gate_time']))
    depol2 = depolarizing_error(model_params['2QErr'], num_qubits=2).compose(thermal_relaxation_error(t1=model_params['T1'], 
                                    t2=model_params['T2'],
                                    time=model_params['2q_gate_time']))
    readout_error = ReadoutError([
        [1-model_params['meas1_prep_0'], model_params['meas1_prep_0']], 
        [model_params['meas0_prep_1'], 1-model_params['meas0_prep_1']]])
    model = NoiseModel()
    # model.add_all_qubit_quantum_error(terr, instructions=['id'])
    model.add_all_qubit_quantum_error(depol1, instructions=['x',  'sx'])
    model.add_all_qubit_quantum_error(depol2, instructions=['cx', 'ecr'])
    model.add_all_qubit_readout_error(readout_error)
    return model

def get_coupling_map(name: str, n_qubits: int):
    if 'ibm' in name:
        cmap = CouplingMap.from_heavy_hex(distance=3)
        G = nx.Graph()    
        G.add_edges_from(list(cmap.get_edges()))
        Gsub, subset = get_snowball_sample(G, n_qubits, 1, True)[0]
        Gsub = nx.convert_node_labels_to_integers(Gsub)
        cmap = CouplingMap(list(Gsub.edges()))
        apsp = np.array(ig.Graph.from_networkx(Gsub).distances())
    else:
        cmap = CouplingMap.from_full(num_qubits=n_qubits)
        apsp = np.ones((cmap.size(), cmap.size()))
        apsp -= np.eye(cmap.size())
    return cmap, apsp

# depolarizing_error = 
def get_molecule(name: str, basis='sto3g', geometry=None):
    molecule = molecule_map[name.lower()]
    if geometry is not None:
        molecule.coords = geometry
    # breakpoint()
    np.random.seed(0)
    problem = PySCFDriver.from_molecule(molecule, 
                                        basis=basis).run()
    return problem

# mapper = ParityMapper(num_particles=(3,3))
mapper = JordanWignerMapper()
def get_ground_state(problem) -> tuple:
    solver = NumPyMinimumEigensolver()
    algo = GroundStateEigensolver(mapper, solver)
    result = algo.solve(problem)
    return result.raw_result.eigenstate, result.eigenvalues[0]


def sign(bit):
    return -1 if bit else 1

def run_fidelity_test(problem_name, backend_name, geometry=None, sv=None, problem= None):
    if problem is None:
        problem = get_molecule(problem_name, geometry=geometry) 
        n_qubits = problem.num_spatial_orbitals * 2
        qb_problem = mapper.map(problem.second_q_ops()[0])
    elif isinstance(problem, SparsePauliOp):
        qb_problem = problem
        n_qubits = problem.num_qubits
        
    noise_model: NoiseModel = get_noise_model(backend_name)   

    cmap, apsp = get_coupling_map(backend_name, n_qubits)
    edges = set(cmap.get_edges())
    if sv is None:
        sv, ground_state = get_ground_state(problem)
    else:
        ground_state = sv.expectation_value(qb_problem)
    ident = 'I' * n_qubits
    problem_oplist = []
    offset = 0
    # breakpoint()
    
    for op, coeff in qb_problem.to_list():
        if op == ident:
            offset = coeff
            continue
        problem_oplist.append((op, coeff))
    baseline_circuit = QuantumCircuit(n_qubits)
    baseline_circuit.set_statevector(sv)
    noise_sim = AerSimulator(device='GPU', 
                             noise_model=noise_model,
                             method='density_matrix')
    
    dflist = []
    for kernel, args in [
                        # ('qwc', {}), 
                         ('hec', {}),
                        #  ("galic", {}),
                         #('fc', {})
                         ]:
        if kernel == "fc" or kernel == 'qwc':
            partition, circuits, rotations, parities = \
                sorted_insertion(problem_oplist, 
                                method=kernel, 
                                overlap=False, 
                                **args)
        elif kernel == 'galic':
            
            partition, circuits, rotations, parities,_ = \
                galic_sorted_insertion(problem_oplist, 
                                overlap=False,
                                layout=np.arange(n_qubits),
                                graph=list(cmap.get_edges()),
                                error=device_map[backend_name]['2QErr'],
                                epsilon=1e-2)
        elif kernel == 'hec':
            partition, circuits, rotations, parities = \
                hec_sorted_insertion(problem_oplist, 
                                     coupling_graph=set(cmap.get_edges()))
        coeff_key = dict(problem_oplist)
        seen = set()
        for p in partition:
            for pauli, coeff in p:
                try:
                    assert coeff_key[pauli] == coeff
                except AssertionError:
                    breakpoint()
                assert pauli not in seen
                seen.add(pauli)
        bias = 0
        expval_sum = 0
        var_sum = 0
        sample_var_sum = 0
        mean_fidelity = 0
        data = []
        baseline_ene = sv.expectation_value(
            SparsePauliOp.from_list(problem_oplist))
        other_ene = sum([sv.expectation_value(
            SparsePauliOp.from_list(i)).real for i in partition])
        for part, circ, rotation, parity in tqdm(zip(partition, 
                                                circuits,
                                                rotations,
                                                parities),
                                                 total=len(partition)):
            circ.remove_final_measurements()
            sv_measure = sv.evolve(circ)
            assert circ.num_qubits == cmap.size()
            tcirc = transpile(circ, 
                              optimization_level=0,
                              basis_gates=['rz', 'sx', 'cx', 'x'],
                              coupling_map=cmap)
            if kernel == 'hec':
                assert(circ.count_ops().get('cz',0) == tcirc.count_ops().get('cx',0))
            layout = tcirc.layout.final_index_layout()      
            # breakpoint()      
            diagonal_op = SparsePauliOp.from_list([
                (rotation[i],
                 coeff * sign(p))
                for (i, coeff), p in zip(part, parity)
            ])
            # opmat = torch.tensor(diagonal_op.to_matrix(), device='cuda:0')
            # opmat2 = opmat @ opmat
            # svtorch = torch.tensor(sv_measure.data, device='cuda:0')
            if circ.num_qubits < 13:
                opmat = torch.tensor(diagonal_op.to_matrix(), device='cuda:0')
                opmat2 = opmat @ opmat
                svtorch = torch.tensor(sv_measure.data, device='cuda:0')
                exp1_ideal = float(svtorch.conj().dot(opmat.mv(svtorch)).real)
                exp2_ideal = float(svtorch.conj().dot(opmat2.mv(svtorch)).real)
                opmat = torch.tensor(diagonal_op.to_matrix(), device='cuda:0')
                opmat2 = opmat @ opmat
            else:
                op2 = diagonal_op @ diagonal_op
                exp1_ideal = sv_measure.expectation_value(diagonal_op)
                exp2_ideal = sv_measure.expectation_value(op2)
            if circ.depth() > 0:
                tcirc.save_density_matrix()
                perm = Permutation(n_qubits, layout)
                dm_circ = baseline_circuit.compose(tcirc)
                res = noise_sim.run(dm_circ).result()
                # breakpoint()
                dm = res.results[0].data.density_matrix
                dm = dm.evolve(perm)
                # sv_measure = sv_measure.evolve(perm.inverse())
                # breakpoint()
                # fidelity = float(svtorch.conj().inner(dmtorch.mv(svtorch)).real)
                fidelity = -1
                if circ.num_qubits < 13:
                    dmtorch = torch.tensor(dm.data, device='cuda:0')
                    exp1 = float((opmat @ dmtorch).trace().real)
                
                    exp2 = float((opmat2 @ dmtorch).trace().real)
                    fidelity = float(svtorch.conj().inner(dmtorch.mv(svtorch)).real)
                    # assert fidelity > 0.999999
                else:
                    exp1 = dm.expectation_value(diagonal_op)
                    exp2 = exp2_ideal
                # exp1 = dm.expectation_value(diagonal_op)
                # exp2 = dm.expectation_value(op2)
            else:
                dm = sv_measure
                # dmtorch = svtorch
                exp1 = exp1_ideal
                exp2 = exp2_ideal
                fidelity = 1
            expval_sum += exp1_ideal
            
            n_2q = tcirc.count_ops().get('cx', 0) + \
                tcirc.count_ops().get('ecr', 0) 
            depth = tcirc.depth()
            data.append([kernel, 
                         problem_name, 
                         backend_name,
                         exp1,
                         exp1_ideal,
                         exp2,
                         exp2_ideal,
                         fidelity, 
                         depth, 
                         n_2q])            
        nparts = len(partition)
        mean_fidelity /= nparts
        df = pd.DataFrame(data=data,
                            columns=['kernel', 
                                    'molecule', 
                                    'backend',
                                    'expect',
                                    'expect_ideal',
                                    'expect_sq',
                                    'expect_sq_ideal',
                                    'fidelity', 
                                    'depth',
                                    'n_2qubit'])
        dflist.append(df)
    return pd.concat(dflist)

def run_bias_test(problem_name, backend_name, geometry=None, sv=None, problem= None):
    if problem is None:
        problem = get_molecule(problem_name, geometry=geometry) 
        n_qubits = problem.num_spatial_orbitals * 2
        qb_problem = mapper.map(problem.second_q_ops()[0])
    elif isinstance(problem, SparsePauliOp):
        qb_problem = problem
        n_qubits = problem.num_qubits
        
    noise_model: NoiseModel = get_noise_model(backend_name)   

    cmap, apsp = get_coupling_map(backend_name, n_qubits)
    if sv is None:
        sv, ground_state = get_ground_state(problem)
    else:
        ground_state = sv.expectation_value(qb_problem)
    ident = 'I' * n_qubits
    problem_oplist = []
    offset = 0
    # breakpoint()
    
    for op, coeff in qb_problem.to_list():
        if op == ident:
            offset = coeff
            continue
        problem_oplist.append((op, coeff))
    baseline_circuit = QuantumCircuit(n_qubits)
    baseline_circuit.set_statevector(sv)
    noise_sim = AerSimulator(device='GPU', 
                            #  noise_model=noise_model,
                             method='density_matrix')
    
    dflist = []
    for kernel, args in [('qwc', {}), 
                         ('hec', {"pathlengths": apsp}),
                         ("galic", {}),
                         ('fc', {})]:
        if kernel != "galic":
            partition, circuits, rotations, parities = \
                sorted_insertion(problem_oplist, 
                                method=kernel, 
                                overlap=False, 
                                **args)
        else:
            
            partition, circuits, rotations, parities,_ = \
                galic_sorted_insertion(problem_oplist, 
                                overlap=False,
                                circuit=baseline_circuit.measure_all(inplace=False),
                                graph=list(cmap.get_edges()),
                                error=device_map[backend_name]['2QErr'],
                                epsilon=1e-2)
        bias = 0
        expval_sum = 0
        var_sum = 0
        sample_var_sum = 0
        mean_fidelity = 0
        seen = dict([
            (i, 0) for i in problem_oplist
        ])
        for part, circ, rotation, parity in tqdm(zip(partition, 
                                                circuits,
                                                rotations,
                                                parities),
                                                 total=len(partition)):
            for p in part:
                seen[p] += 1
            circ.remove_final_measurements()
            diagonal_op = SparsePauliOp.from_list([
                (rotation[i],
                 coeff * sign(p))
                for (i, coeff), p in zip(part, parity)
            ])
            sv_measure = sv.evolve(circ)
            assert circ.num_qubits == cmap.size()
            tcirc = transpile(circ, 
                              optimization_level=0,
                              basis_gates=['rz', 'sx', 'cx', 'x'],
                              coupling_map=cmap)
            layout = tcirc.layout.final_index_layout()      
            # breakpoint()      
            opmat = torch.tensor(diagonal_op.to_matrix())
            svtorch = torch.tensor(sv_measure.data)
            if circ.depth() > 0:
                tcirc.save_density_matrix()
                perm = Permutation(n_qubits, layout)
                dm_circ = baseline_circuit.compose(tcirc)
                res = noise_sim.run(dm_circ).result()
                # breakpoint()
                dm = res.results[0].data.density_matrix
                dm = dm.evolve(perm)
                # sv_measure = sv_measure.evolve(perm.inverse())
                # breakpoint()
                dmtorch = torch.tensor(dm.data)
                exp1 = (opmat @ dmtorch).trace()
            else:
                dm = sv_measure
                dmtorch = svtorch
                exp1 = opmat.mv(dmtorch).dot(dmtorch.conj())
                
            exp1_ideal = float(svtorch.conj().dot(opmat.mv(svtorch)).real)
            exp2 = float(svtorch.conj().dot((opmat @ opmat).mv(svtorch)).real)
            expval_sum += exp1
            
            var_val = exp2 - exp1_ideal**2
            sample_var_sum += np.sqrt(var_val)
            var_sum += var_val
        nparts = len(partition)
        mean_fidelity /= nparts
        for v in seen.values():
            assert v == 1
        df = pd.DataFrame(data=[[(expval_sum + offset).real, 
                                (ground_state).real, 
                                (expval_sum + offset - ground_state).real, 
                                sample_var_sum**2,
                                nparts,
                                mean_fidelity]],
                            columns=['exp_noise', 
                                    'exp_true', 
                                    'bias', 
                                    'sample_var',
                                    'n_partitions',
                                    'mean_fidelity'])
        df['method'] = kernel
        df['backend'] = backend_name
        df['molecule'] = problem_name
        dflist.append(df)
    return pd.concat(dflist)
            
    # breakpoint()
    # for kernel_name in 
    
if __name__ == '__main__':
    molecule_dflist = []
    for molecule in ['H4', 'H6', 'LiH', 'H2O', 'BeH2']:
        for backend in ['ibmq_sherbrooke', 'ibmq_torino']:
            df = run_fidelity_test(molecule, backend)
            # df['iad'] = iad
            df.to_csv(f'fidelity_test_hec_graph_state_fix_{molecule}_{backend}.csv')
            molecule_dflist.append(df)
    df_composite = pd.concat(molecule_dflist)
    df_composite.to_csv(f'bias_fidelity_test_overall_hec_fix.csv')