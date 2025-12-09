import networkx as nx
import qiskit as qk
from qiskit.circuit import Parameter, QuantumCircuit
from typing import Iterable
from openfermion.chem.molecular_data import MolecularData
from openfermion.transforms import (get_fermion_operator, jordan_wigner,
                                    bravyi_kitaev, parity_code)
import numpy as np
import igraph as ig
from qiskit.providers import Backend
from scipy.optimize import minimize
from group_vqa.grouping.utils import CommRel, remove_idle_qwires
from group_vqa.measure.measurement_circuit import MeasurementUnitary
from group_vqa.grouping.interpolate import get_approx_min_partition
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit.result import sampled_expectation_value

class Hamiltonian:
    """Class for storing/grouping/estimating Pauli-formatted
        Hamiltonians
    """

    def __init__(
            self,
            pauli_hamiltonian: Iterable,
            n_qubits: int,
            method: str = 'jw',
            alpha: float = 1.0,
            offset: float = 0.0,
            name: str = None):
        self.pauli_hamiltonian = pauli_hamiltonian
        self.coeff_dict = dict(self.pauli_hamiltonian)
        self.method = method
        self.n_qubits = n_qubits
        self.name = name
        self.construct_graphs()
        self.offset = offset

    def sampled_energy(self,
                       observable_maps: list,
                       paritylist: list,
                       countlist: list,
                       coeffs: list = None):
        # breakpoint()
        if coeffs is None:
            coeffs = [np.ones(len(i)) for i in observable_maps]
        ene = self.offset
        # breakpoint()
        for group_map, parity, counts, coeffs_i in zip(observable_maps,
                                                       paritylist,
                                                       countlist,
                                                       coeffs):
            observation_list = dict([(i, sampled_expectation_value(counts, i))  
                                    for i in group_map.values()])
            for p, (basepauli, samplepauli), coeff in zip(parity, 
                                                          group_map.items(),
                                                          coeffs_i):
                contribution = coeff * self.coeff_dict[basepauli] *\
                    observation_list[samplepauli]
                sign = 1 if abs(p) < 1e-10 else -1
                ene += sign * contribution
        return ene.real
    
    def energy(self,
                       observable_maps: list,
                       paritylist: list,
                       expectlist: list):
        ene = self.offset
        for group_map, parity, expectations in zip(observable_maps,
                                             paritylist,
                                             expectlist):
            observation_list = dict([(i, e)  
                                     for i,e in zip(group_map.values(), 
                                                    expectations)])
            for p, (basepauli, samplepauli) in zip(parity, group_map.items()):
                contribution = self.coeff_dict[basepauli] *\
                    observation_list[samplepauli]
                sign = 1 if p == 0 else -1
                ene += sign * contribution
        # breakpoint()
        return ene.real
    
    def construct_graphs(
            self):
        qwc_commutation_edges = []
        gc_commutation_edges = []
        maxweight = max([abs(p[1].real) for p in self.pauli_hamiltonian])
        for u, p1 in enumerate(self.pauli_hamiltonian):
            for index, p2 in enumerate(self.pauli_hamiltonian[u+1:]):
                v = index + u + 1
                qwc, gc = CommRel(p1[0], p2[0])
                weight = np.sqrt(abs(p1[1] * p2[1]))
                if qwc:
                    qwc_commutation_edges.append((u, v, weight))
                    assert gc
                if gc:
                    gc_commutation_edges.append((u, v, weight))
        self.G_GC = nx.Graph()
        self.G_QWC = nx.Graph()
        self.G_GC.add_weighted_edges_from(gc_commutation_edges, 
                                          key='GC', 
                                          label='GC', 
                                          color='blue')
        self.G_QWC.add_weighted_edges_from(qwc_commutation_edges, 
                                           key='QWC', 
                                           label='QWC', 
                                           color='red')

    def _ncd_partition(self,
                       use_weight: bool) -> Iterable:
        if use_weight:
            weight = 'weight'
        else:
            weight = np.ones(self.G_GC.number_of_edges())
        G_ig = ig.Graph.from_networkx(self.G_GC)
        partition = G_ig.community_leiden(objective_function='modularity',
                                          resolution=1.5,
                                          weights=weight)
        membership = partition.membership
        partitions = [set() for i in range(max(partition.membership) + 1)]
        for i, part in enumerate(membership):
            partitions[part].add(i)
        return partitions

    def _clique_partition(self) -> Iterable:
        return get_approx_min_partition(self.G_GC)

    def partition(self, 
                  method: str = 'ncd',
                  use_weight: bool = False) -> Iterable:
        if method == 'ncd':
            return self._ncd_partition(use_weight)
        else:
            return self._clique_partition()

    def apply_qwc_filter(self,
                         initial_partition: Iterable,
                         beta: float = 0.3,
                         alpha: float = 1.0):
        # Rename data structures for convenience
        G_GC = self.G_GC
        G_QWC = self.G_QWC

        # Resulting data structures
        cliques = []
        commutation_relation = []

        # To make operation a bit more efficient (particularly for dense G_GC graph), construct subgraphs up front
        #   O( |E| + |V| ) instead of O( len(initial_partition) * (|E| + |V|) )
        membership = np.zeros(self.G_GC.number_of_nodes()).astype(int)
        added = set()
        for i, part in enumerate(initial_partition):
            for node in part:
                membership[node] = i
                added.add(node)
        # Find all of the induced subgraphs for the GC graph
        edgelists = [[] for _ in range(len(initial_partition))]
        for (u, v) in G_GC.edges():
            if membership[u] == membership[v]:
                edgelists[membership[u]].append((u, v))
        graphs_gc = []
        for elist, part in zip(edgelists, initial_partition):
            g = nx.Graph()
            g.add_nodes_from(part)
            g.add_edges_from(elist)
            graphs_gc.append(g)


        # Find all of the induced subgraphs for the QWC graph
        edgelists = [[] for _ in range(len(initial_partition))]
        for (u, v) in G_QWC.edges():
            if membership[u] == membership[v]:
                edgelists[membership[u]].append((u, v))
        graphs_qwc = []
        for elist, part in zip(edgelists, initial_partition):
            g = nx.Graph()
            g.add_nodes_from(part)
            g.add_edges_from(elist)
            graphs_qwc.append(g)

        for part, G1, G2 in zip(initial_partition, graphs_gc, graphs_qwc):
            Np = len(part)
            if Np == 1:
                commutation_relation.append("QWC")
                cliques.append(part)
                continue

            density_GC = (G1.number_of_edges() /
                            (G1.number_of_nodes() *
                            (G1.number_of_nodes()-1) // 2))
            # try:
            density_QWC = (G2.number_of_edges() /
                            (G2.number_of_nodes() *
                            (G2.number_of_nodes()-1) // 2))
            # except:

            # Can make this more efficient
            rnd = np.log(np.random.uniform(0, 1))
            # print(rnd, -beta * density_GC / density_QWC, len(part))
            if (alpha * density_QWC >= density_GC or
                (density_QWC > 0 and
                    rnd < -beta * np.log(density_GC / (density_QWC)))):
                if density_QWC == 1.0:
                    commutation_relation.append("QWC")
                    cliques.append(part)
                    continue
                smol_cliques = get_approx_min_partition(G2)
                commutation_relation += ['QWC'] * len(smol_cliques)
            else:
                if density_GC == 1.0:
                    commutation_relation.append("GC")
                    cliques.append(part)
                    continue
                smol_cliques = get_approx_min_partition(G1)
                commutation_relation += ['GC'] * len(smol_cliques)
            cliques += smol_cliques
        # self.cliques = cliques
        # self.commutation_relation = commutation_relation
        pauli_cliques = [
            [self.pauli_hamiltonian[i] for i in j] for j in cliques
        ]
        return pauli_cliques, commutation_relation
        # return cliques, commutation_relation

    @classmethod
    def from_of_molecule(
            cls,
            molecule: MolecularData,
            method: str = 'jw',
            active_space_start: int = 0,
            active_space_stop: int = 2,
            **kwargs) -> 'Hamiltonian':
        """_summary_

        Args:
                molecule (MolecularData): OpenFermion molecule
                method (str, optional): Operator mapping to Pauli strings.
                    Options are 'jw' for Jordan-Wigner,
                    'parity', and 'bk' for Bravyi-Kitaev.
                    Defaults to 'JW'.
                active_space_start (int, optional): Starting active space
                    index. Defaults to 0.
                active_space_stop (int, optional): Cutoff active space
                    index. Defaults to 2.

        Returns:
                Hamiltonian: Pauli operator
        """
        # Get the Hamiltonian in an active space.
        molecular_hamiltonian = molecule.get_molecular_hamiltonian(
                    occupied_indices=range(active_space_start),
                    active_indices=range(active_space_start,
                                         active_space_stop))
        # Map operator to fermions and qubits.
        fermion_hamiltonian = get_fermion_operator(molecular_hamiltonian)
        if method == 'jw':
            qubit_hamiltonian = jordan_wigner(fermion_hamiltonian)
        elif method == 'bk':
            qubit_hamiltonian = bravyi_kitaev(fermion_hamiltonian)
        elif method == 'parity':
            qubit_hamiltonian = parity_code(fermion_hamiltonian)
        qubit_hamiltonian.compress()
        result = []
        n_qubits = molecular_hamiltonian.n_qubits
        for op, coeff in qubit_hamiltonian.__dict__['terms'].items():
            pauli = np.array(['I'] * n_qubits)
            for pos, p in op:
                pauli[pos] = p
            result.append((pauli, coeff))
        return Hamiltonian(result, n_qubits=n_qubits, method=method, **kwargs)

    @classmethod
    def from_json(
            cls,
            filepath: str,
            method: str = 'jw') -> 'Hamiltonian':
        """_summary_

        Args:
                filepath (str): Path to file containing Pauli
                    string Hamiltonian
                method (str, optional): Operator mapping to Pauli strings.
                    Options are 'jw' for Jordan-Wigner,
                    'parity', and 'bk' for Bravyi-Kitaev. Defaults to 'jw'.

        Returns:
                Hamiltonian: Pauli operator
        """
        # Get the Hamiltonian in an active space.
        with open(filepath) as infile:
            result = filepath.loads(infile.read())

        result = [(np.array([i.upper() for i in u]), float(complex(v).real)) for u, v in result.items()]
        n_qubits = max([len(i) for i in result])
        return Hamiltonian(result, n_qubits=n_qubits, method=method)

    @classmethod
    def from_textfile(cls,
                      path,
                      method: str,
                      sparse_format: bool = False) -> 'Hamiltonian':
        """Build Hamiltonian from textfile.

        Args:
            path (_type_): Path to input file
            method (_type_): _description_
            sparse_format (bool): Determines expected format. 
                'True' will expect strings of the form 'X0 Y2 X5' for 'XIYIIX'
                'False' will expect 'XIYIIX' explicitly

        Returns:
            Hamiltonian
        """
        with open(path) as infile:
            _, n_qubits = infile.readline().strip().split()
            n_qubits = int(n_qubits)
            pauli_list = []
            for line in infile:
                args = line.strip().split()
                if len(args) < 1:
                    continue
                coeff = float(args[0])
                if sparse_format:
                    string = np.array(['I'] * n_qubits)
                    for pauli in args[1:]:
                        op = pauli[0]
                        ind = n_qubits - 1 - int(pauli[1:])
                        string[ind] = op
                else:
                    string = args[1]
                pauli_list.append((string, coeff))
        return Hamiltonian(pauli_list,
                           n_qubits=n_qubits,
                           method=method)

    def construct_unitaries(self,
                            pauli_groups: Iterable,
                            ansatz: QuantumCircuit = None,
                            **transpile_kwargs) -> tuple:
        """Construct the measurement unitaries along with the

        Args:
            pauli_groups (Iterable): _description_

        Returns:
            tuple: (MeasurementUnitary list,
                    Measurement circuit list,
                    Target->Diagonal Pauli map,
                    Target->Diagonal parity values)
        """
        unitaries = []
        circuits = []
        rotations = []
        parity_list = [] 
        added = 0
        if ansatz is not None:
            qb_indices = dict([
                        (j._index, i)
                        for i, j in enumerate(ansatz.qubits)])
            qb_map = np.arange(ansatz.num_qubits)
            for m in ansatz:
                if m.operation.name == 'measure':
                    added += 1
                    qb_map[m.clbits[0]._index] = qb_indices[m.qubits[0]._index]
                    if added == ansatz.num_qubits:
                        break
        for pauli_strings in pauli_groups:
            unitary = MeasurementUnitary(pauli_strings)
            unitaries.append(unitary)
            circ, parity, rotation = unitary.construct()
            if transpile_kwargs != {}:
                if ansatz is not None:
                    circ = qk.transpile(ansatz.compose(circ),
                                        **transpile_kwargs)
                else:
                    circ = qk.transpile(circ,
                                        **transpile_kwargs)
                circ = remove_idle_qwires(circ)
            else:
                if ansatz is not None:
                    circ = ansatz.compose(circ)
            circuits.append(circ)
            parity_list.append(parity)
            rotations.append(rotation)
        return unitaries, circuits, rotations, parity_list
    
    def make_ansatz(self, reps=1) -> QuantumCircuit:
        """Construct the parameterized UCC operator corresponding 
            to the Hamiltonian

        Args:
            reps (int, optional): Number of Trotter steps. Defaults to 1.
        
        Returns:
            qiskit.circuit.QuantumCircuit: Trotterized UCC circuit
        """
        # Number of qubits
        Nq = self.n_qubits
        # Nq qubits and classical registers
        circuit = QuantumCircuit(Nq, Nq)
        for r in range(reps):
            for i, (string, coeff) in enumerate(self.pauli_hamiltonian):
                par = coeff * Parameter(f'theta_[{r},{i}]')
                oplist = []
                for j, op in enumerate(string[::-1]):
                    if op == 'I':
                        continue
                    oplist.append((j, op))
                nops = len(oplist)
                if nops == 0:
                    continue
                for (j, op) in (oplist):
                    if op == 'X':
                        circuit.h(qubit=j)
                    if op == 'Y':
                        circuit.rz(phi=-np.pi / 2, qubit=j)
                        circuit.h(qubit=j)
                for ind, (j, op) in enumerate(oplist[1:][::-1]):
                    circuit.cx(j, oplist[nops-ind-2][0])
                if oplist[0][1] == 'X':
                    circuit.rx(par, oplist[0][0])
                elif oplist[0][1] == 'Y':
                    circuit.ry(par, oplist[0][0])
                elif oplist[0][1] == 'Z':
                    circuit.rz(par, oplist[0][0])
                    
                for ind, (j, op) in enumerate(oplist[1:]):
                    circuit.cx(j, oplist[ind][0])
                    
                for ind, (j, op) in enumerate(oplist):
                    if op == 'X':
                        circuit.h(qubit=j)
                    if op == 'Y':
                        circuit.h(qubit=j)
                        circuit.rz(phi=np.pi / 2, qubit=j)
        return circuit
    
    @classmethod
    def get_shot_counts(cls,
                        estimator,
                        circlist,
                        pauli_mapping,
                        shot_distribution,
                        params):
        """Get the sample distribution for constructed circuits

        Args:
            estimator (qiskit.providers.Backend): Simulator or quantum backend
            circlist (Iterable[qiskit.circuit.QuantumCircuit]): List of
                circuits to simulate (all of the form ansatz + measurement)
            pauli_mapping (Iterable[dict]): List of mappings for each target
                Pauli op to an operator in the diagonalized basis
            shot_distribution (Iterable[int]): List of shot counts for
                each Pauli group
            params (np.ndarray): Ansatz parameter values

        Returns:
            Iterable[dict]: List of sample distributions
        """
        countlist = []
        
        for circuit, mapping, shots in zip(circlist, 
                                           pauli_mapping, 
                                           shot_distribution):
            pansatz = circuit.assign_parameters(
                dict([(u, pval)
                      for u, pval in zip(circuit.parameters, params)]))
            job = estimator.run(pansatz, shots=shots)
            res = job.result()
            countlist.append(res.get_counts())
        return countlist
    
    def get_ground_state(self, 
                         shot_distribution: Iterable[int],
                         pauli_mapping: Iterable[dict],
                         estimator: Backend,
                         circlist: Iterable[QuantumCircuit],
                         parity_list: Iterable[np.ndarray]):
        """VQE Training loop

        Args:
            shot_distribution (Iterable[int]): Shot counts for
                each Pauli group
            pauli_mapping (Iterable[dict]): Mapping from Pauli strings
                of interest to operators in the computational basis
            estimator (Backend): Simulator or quantum backend instance
                for sampling
            circlist (Iterable[QuantumCircuit]): List of transpiled
                ansatz+measurement circuits for simulation
            parity_list (Iterable[np.ndarray]): List of target->diagonal
                Pauli parity arrays

        Returns:
            scipy.optimize.OptimizeResult, dict: Optimization result
                (with parameter vector) and the callback dictionary
        """
        
        callback_dict = {
            "prev_vector": None,
            "iters": 0,
            "cost_history": [],
        }

        def cost_func(params,
                      hamiltonian: Hamiltonian,
                      estimator: Backend):
            """Return estimate of energy from estimator

            Parameters:
                params (ndarray): Array of ansatz parameters
                ansatz (QuantumCircuit): Parameterized ansatz circuit
                hamiltonian (Hamiltonian): Hamiltonian object used for
                    data storage and energy computation
                estimator (Backend): Estimator primitive instance
                callback_dict: dictionary for storing intermediate results

            Returns:
                float: Energy estimate
            """

            countlist = Hamiltonian.get_shot_counts(estimator,
                                                    circlist,
                                                    pauli_mapping,
                                                    shot_distribution,
                                                    params)
            energy = hamiltonian.sampled_energy(pauli_mapping, 
                                                parity_list, 
                                                countlist)
            callback_dict["iters"] += 1
            callback_dict["prev_vector"] = params
            callback_dict["cost_history"].append(energy)
            print(f"Iters. done: {callback_dict['iters']}" +
                  f" [Current cost: {energy}]" +
                  f" [Current params: {params}]")

            return energy
        res = minimize(cost_func,
                       x0=np.random.rand(circlist[0].num_parameters),
                       args=(self, estimator),
                       method='cobyla')
        return res, callback_dict
    