import numpy as np
from typing import Iterable
from qiskit.circuit import QuantumCircuit, CircuitInstruction
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from group_vqa.grouping.utils import make_stabilizer_matrix
from group_vqa.stabilizers.BinaryMatrix import BinaryMatrix
from group_vqa.stabilizers.Tableau_simplify import Tableau_Phaseless

""" Utilities for constructing measurement unitaries for
    (possibly over/incomplete) commuting Pauli groups
    Reduction converts a starting stabilizer state into the
    computational basis state:

    $$ \\begin{pmatrix}
    I_N\\
    0_N\\end{pmatrix}$$

    using a series of (stored) classical rotations and a quantum
    measurement circuit. We use the CNOT method described in [1]


    [1] O. Crawford, B. van Straaten, D. Wang, T. Parks,
        E. Campbell, and S. Brierley, “Efficient quantum measurement of Pauli
        operators in the presence of finite sampling error,”
        Quantum, vol. 5, p. 385, Jan. 2021, doi: 10.22331/q-2021-01-20-385.


"""
lookup = {
    'h': {
        'X': ('Z', 1),
        'Y': ('Y', -1),
        'I': ('I', 1),
        'Z': ('X', 1)},
    's': {
        'X': ('Y', 1),
        'Y': ('X', -1),
        'I': ('I', 1),
        'Z': ('Z', 1)},
    'cx': {
        'XX': ('XI', 1.0),
        'XY': ('YZ', 1.0),
        'XZ': ('YY', -1.0),
        'YX': ('YI', 1.0),
        'YY': ('XZ', -1.0),
        'YZ': ('XY', 1.0),
        'ZX': ('ZX', 1.0),
        'ZY': ('IY', 1.0),
        'ZZ': ('IZ', 1.0),
        'IX': ('IX', 1.0),
        'XI': ('XX', 1.0),
        'IY': ('ZY', 1.0),
        'YI': ('YX', 1.0),
        'IZ': ('ZZ', 1.0),
        'ZI': ('ZI', 1.0),
        'II': ('II', 1.0),
    },
    'cz': {
        'XX': ('YY', 1.0),
        'XY': ('YX', -1.0),
        'XZ': ('XI', 1.0),
        'YX': ('XY', -1.0),
        'YY': ('XX', 1.0),
        'YZ': ('YI', 1.0),
        'ZX': ('IX', 1.0),
        'ZY': ('IY', 1.0),
        'ZZ': ('ZZ', 1.0),
        'IX': ('ZX', 1.0),
        'XI': ('XZ', 1.0),
        'IY': ('ZY', 1.0),
        'YI': ('YZ', 1.0),
        'IZ': ('IZ', 1.0),
        'ZI': ('ZI', 1.0),
        'II': ('II', 1.0)
    }
}
class GraphStateException(Exception):
    pass

class MeasurementUnitary:
    """Class for constructing a unitary measurement circuit and associated 
    recovery matrix for a group of commuting Pauli strings
    """
    def __init__(self, pauli_group: Iterable):
        """Ctor

        Args:
            pauli_group (Iterable): List of (pauli string, coefficient) pairs.
            We assume that they all commute
        """
        # Separate out the Pauli strings from the coefficients
        self.pauli_strings = [i[0] for i in pauli_group]
        self.coeffs = [i[1] for i in pauli_group]

        self.qwc, self.qubit_assignment, self.mask, self.qwc_mask = self.check_qwc(
            self.pauli_strings)
        
        # Make a binary stabilizer matrix
        self.total_stabilizer = BinaryMatrix(make_stabilizer_matrix(
            pauli_strings=self.pauli_strings))
        tableau = Tableau_Phaseless(self.total_stabilizer.bm.T)
        commval = tableau.check_commute()
        try:
            assert (commval.sum() == 0)
        except:
            breakpoint()
        self.N = len(self.pauli_strings[0])  # Number of qubits
        ac_paulis = ["".join([op for i, op in enumerate(pstr)
                              if self.mask[self.N - 1 - i] == 1])
                     for pstr in self.pauli_strings]
        qwc_paulis = ["".join([op for i, op in enumerate(pstr)
                              if self.qwc_mask[self.N - 1 - i] == 1])
                     for pstr in self.pauli_strings]
        
        self.stabilizer = BinaryMatrix(make_stabilizer_matrix(
            pauli_strings=ac_paulis))
            
        
        tableau = Tableau_Phaseless(self.stabilizer.bm.T)
        commval = tableau.check_commute()
        try:
            assert (commval.sum() == 0)
        except:
            breakpoint()
        # breakpoint()
        # Initialize empty containers
        self.left_rotation = []  # Store qubit changes
        self.rotations = []  # Store classical rotations
        self.stages = []  # Store stabilizer matrix stages (for debugging)
        self.N_ac = int(self.mask.sum())  # Number of anti-commuting qubits
        # Quantum circuit for the measurement unitary
        self.circuit = QuantumCircuit(self.N)
        self.qubit_labels = self.mask.nonzero()[0]

    def construct(self, graph_edges = None):
        self.parity_map = [
            {'X': 1, 'Y': 1, 'Z': 1}
            for _ in range(self.N)]
        self.graph = graph_edges
        # breakpoint()
        if self.qwc:
            self.construct_qwc_circuit(self.qubit_assignment)
        else:
            self.initial_reduction()
            self.full_rankify_x()
            self.reduce_x()
            self.add_paulis()
            self.invert_xmat()
            # self.eliminate_E()
            # self.eliminate_D()
            self.diagonalize_s_graph()
            self.to_computational_basis()
            self.get_parity(self.circuit)
        # breakpoint()
        observables = {}
        for pauli, row in zip(self.pauli_strings, self.rotation.T):
            obs = ''.join(['I' if i == 0 else 'Z'
                           for i in row[::-1]])
            # breakpoint()
            observables[''.join(pauli)] = obs
        self.circuit.measure_all()
        return self.circuit, self.parity, observables

    @classmethod
    def check_qwc(cls, pauli_list: list):
        Nq = len(pauli_list[0])
        qubit_assignment = ['I'] * Nq
        qwc = True
        mask = np.zeros(Nq)
        qwc_mask = np.zeros(Nq)
        for pauli in pauli_list:
            for i, op in enumerate(pauli):
                if op != 'I':
                    if qubit_assignment[i] == 'I':
                        qubit_assignment[i] = op
                        qwc_mask[Nq - 1 - i] = 1
                    else:
                        qwc = qwc and (op == qubit_assignment[i])
                        if (op != qubit_assignment[i]):
                            
                            qwc_mask[Nq - 1 - i] = 0
                            mask[Nq - 1 - i] = 1
        return qwc, qubit_assignment, mask, qwc_mask
                        
    def construct_qwc_circuit(self, qubit_assignment):
        """Generate a rotation circuit for a QWC group

        Args:
            qubit_assignment (Iterable): List of individual Pauli ops, 
                determines the single qubit gates
        """
        Nq = self.N
        self.parity = np.array([i.count("Y") % 2 for i in self.pauli_strings ])
        # states = self.pauli_strings.copy()
        # self.rotation = np.zeros((Nq, len(self.pauli_strings)))
        
        for i, q in enumerate(qubit_assignment):
            qnum = Nq - i - 1
            if q == 'X':
                self.circuit.h(qnum)
            if q == 'Y':
                # self.parity += 1
                # self.circuit.h(qnum)
                self.circuit.s(qnum)
                self.circuit.h(qnum)
        temp = self.total_stabilizer.bm.toarray()
        self.rotation = (((temp[:self.N, :] > 0) +
                          (temp[self.N:, :] > 0)) > 0).astype(int)
         
        
    @classmethod
    def find_independent_bin(cls, bm: BinaryMatrix) -> np.ndarray:
        """Find the independent columns of `bm`

        # Args:
            bm (BinaryMatrix): Binary matrix. We assume bm has been 
            reduced into row echelon form

        Returns:
            np.ndarray: List of independent column indices
        """
        # Convert to COO format for easier traversal
        mat = bm.bm.tocoo()
        rows_seen = np.zeros(mat.shape[0])
        independent = []
        for u, v in zip(mat.row, mat.col):
            # If this is the leading 1, add the column ID
            # to the independent list
            if rows_seen[u] == 0:
                rows_seen[u] = 1
                independent.append(v) 
        independent = np.array(independent)
    
        return independent

    def initial_reduction(self):
        """Perform the initial reduction (S'_{Start}->S_{Start} from [1]) 
        to a set of independent Paulis
        """
        # Store the initial state
        self.stages.append(self.stabilizer.bm.copy())

        # Reduce the stabilizer matrix to its independent columns
        self.stabilizer.reduction()
        initial_strings = len(self.pauli_strings)

        # Find the independent/dependent column IDs
        independent = self.find_independent_bin(self.stabilizer)
        dependent = np.array(
            list(
                set(np.arange(initial_strings)).difference(independent)
                ))
        dependent = np.sort(dependent)
        self.k = len(independent)  # Store the original matrix rank k

        # Copy the ind. columns from the original matrix (not reduced)
        S_Start = self.stages[-1][:, independent].copy()
        # Get the initial rotation corresponding to the reduction
        R0 = self.stabilizer.bm[:len(independent), :]
        self.rotations.append(R0.copy())
        self.stages.append(S_Start)
        self.stabilizer = BinaryMatrix(S_Start)

    def get_recovery_matrix(self):
        mat = self.rotations[0]

        for R in self.rotations[1:]:
            temp = R @ mat
            mat = temp
        for Q in self.left_rotation:
            temp = Q @ mat
            mat = temp
        return (mat.toarray() % 2)

    def get_measurement_observables(self):
        new_paulis = []
        for row in self.rotation.T:
            string = ''.join([
                'I' if i == 0 else 'Z'
                for i in row
            ])
            new_paulis.append(string)
        return new_paulis

    def get_parity(self, circuit):
        if self.qwc:
            return self.parity, self.rotations
        self.rotation = self.rotations[0]
        for Ri in self.rotations[1:]:
            temp = Ri @ self.rotation
            self.rotation = temp
            self.rotation.data %= 2
        # QR = self.qubit_rotation[self.N_ac:, self.N_ac:]
        # temp = QR @ self.rotation
        # self.rotation = temp
        self.rotation.data %= 2
        self.parity = np.zeros(len(self.pauli_strings))
        self.rotation = self.rotation.toarray()
        total_rotation = self.total_stabilizer.bm.toarray()
        total_rotation = np.logical_or(total_rotation[:self.N, :], 
                                       total_rotation[self.N:, :]).astype(int)
        total_rotation[self.qubit_labels, :] = self.rotation
        self.rotation = total_rotation
        for ind, i in enumerate(self.qwc_mask):
            if i == 1:
                val = self.qubit_assignment[ind]
                for ind2, pauli in enumerate(self.pauli_strings):
                    if pauli[self.N - ind - 1] != 'I':
                        self.rotation[ind][ind2] = 1
                # if val == 'X':
                #     self.circuit.h(self.N - ind - 1)
                # if val == 'Y':
                #     self.circuit.s(self.N - ind - 1)
                #     self.circuit.h(self.N - ind - 1)
        for index, original_string in enumerate(self.pauli_strings):
            basestring = np.array(list(original_string)[::-1])
            signs = np.ones(basestring.shape)
            for i in circuit:
                qubits = i.qubits
                nq = len(qubits)
                name = i.operation.name
                if nq == 1:
                    qind = qubits[0]._index
                    new_op, sign = lookup[name][basestring[qind]]
                    signs[qind] *= sign
                    basestring[qind] = new_op
                else:
                    qind1 = qubits[0]._index
                    qind2 = qubits[1]._index
                    prodstring = basestring[qind1] + basestring[qind2]
                    new_op, sign = lookup[name][prodstring]
                    signs[qind1] *= sign
                    # signs[qind2] *= sign
                    basestring[qind1] = new_op[0]
                    basestring[qind2] = new_op[1]
            binmask = self.rotation[:, index]
            self.parity[index] = (np.prod(signs[binmask == 1]) < 0).astype(int)

    def full_rankify_x(self):
        """Apply Hadamard gates to get the lower portion to full rank
        (S_{Start}->S_1 in [1])
        """
        xmat = BinaryMatrix(self.stabilizer.bm[self.N_ac:, :].T)
        xmat.reduction()
        independent = self.find_independent_bin(xmat)
        dependent = list(set(np.arange(self.N_ac)).difference(independent))
        rows = np.arange(2 * self.N_ac)
        cols = np.arange(2 * self.N_ac)
        for i in dependent:
            self.circuit.h(self.qubit_labels[i])
            rows[i] = i + self.N_ac
            rows[i + self.N_ac] = i
        Q = sp.coo_matrix((np.ones_like(rows), (rows, cols)),
                          shape=(2 * self.N_ac, 2 * self.N_ac))
        # self.left_rotation.append(spla.inv(Q))
        self.stabilizer = BinaryMatrix(Q @ self.stabilizer.bm)
        self.stabilizer.bm.data %= 2
        self.stages.append(self.stabilizer.bm.copy())

    def reduce_x(self):
        """Reduce X matrix to $$\\begin{pmatrix} I_k\\ F \\end{pmatrix}$$,
        where $k$ is the matrix rank. (S_1->S_2 of [1])
        """
        # Now reduce X using Gaussian elimination
        xmat = BinaryMatrix(self.stabilizer.bm[self.N_ac:, :].T)
        xmat.reduction()
        independent = self.find_independent_bin(xmat)
        independent = np.sort(independent)
        # Relabel qubits and store the permutation matrix
        Q = sp.eye(2 * self.N_ac).tocsr()
        
        for i, line in enumerate(independent):
            temp = Q[i+self.N_ac].copy()
            self.qubit_labels[i], self.qubit_labels[line] = \
                self.qubit_labels[line], self.qubit_labels[i]
            Q[i+self.N_ac] = Q[line+self.N_ac].copy()
            Q[line+self.N_ac] = temp
            temp = Q[i].copy()
            Q[i] = Q[line].copy()
            Q[line] = temp
        # Store the classical rotation
        Rinv = BinaryMatrix(self.stabilizer.bm[self.N_ac:, :][independent, :])
        R = Rinv.inverse()
        # R.data %= 2
        # self.qubit_rotation = spla.inv(Q)
        # breakpoint()
        self.stabilizer = BinaryMatrix(Q @ self.stabilizer.bm @ R)
        self.stabilizer.bm.data %= 2
        self.stages.append(self.stabilizer.bm.copy())
        self.rotations.append(Rinv.bm.copy())

    def append_paulis(self, pauli_string: str):
        """Append an explicit Pauli string to the Pauli list
        
        Args:
            pauli_string (str): N-qubit string of X,Y,Z,I Pauli operators
        """
        self.pauli_strings.append(pauli_string)
        tableau = Tableau_Phaseless.convert_back(pauli_string)
        stabilizer = tableau.tableau.T
        self.stabilizer = BinaryMatrix(
            sp.hstack([self.stabilizer.bm, stabilizer]))

    def add_paulis(self):
        """Generate new Pauli string (S_2->S_3 of [1])
        """
        if self.N_ac == self.k:
            return
        D = self.stabilizer.bm[self.k:self.N_ac, :]
        N = self.N_ac
        k = self.k
        new_paulis = sp.vstack([D.tocsr().T,
                                sp.csr_matrix((N-k, N-k)),
                                sp.csr_matrix((k, N-k)),
                                sp.eye(N-k)])
        self.stabilizer = BinaryMatrix(
            sp.hstack([self.stabilizer.bm, new_paulis])) 
        R = sp.vstack([
                sp.eye(self.k).tocsr(),
                sp.csr_matrix((self.N_ac-self.k, self.k))]).tocsr()
        R.data %= 2
        self.rotations.append(R.copy())
        # Sanity check, make sure that the new Pauli strings commute
        tableau = Tableau_Phaseless(self.stabilizer.bm.T)
        commval = tableau.check_commute()
        try:
            assert (commval.sum() == 0)
        except:
            breakpoint()
        self.stages.append(self.stabilizer.bm.copy())
        if self.stabilizer.bm.max() == 2:
            breakpoint()


    def invert_xmat(self):
        """Cancel lower block of X matrix using gaussian elimination. 
        It should be I_n after this and the Z matrix should be symmetric
        (S_3->S_4 without diagonal cancellation)
        """
        xmat = BinaryMatrix(self.stabilizer.bm[self.N_ac:, :])
        R3 = xmat.inverse()
        # R3.data %= 2
        self.rotations.append(R3.copy())
        self.stabilizer = BinaryMatrix(self.stabilizer.bm @ R3)
        self.stabilizer.bm.data %= 2
        self.stages.append(self.stabilizer.bm.copy())

        if self.stabilizer.bm.max() == 2:
            breakpoint()
        self.parity_stage = self.stabilizer.bm

    def diagonalize_s_graph(self):
        """Final step of CZ construction (S_4->S_End of [1])
        """
        
        mat = self.stabilizer.bm
        self.graph_state = mat.toarray()
        # breakpoint()
        for i in range(self.N_ac):
            # breakpoint()
            if mat[i, i] == 0:
                self.circuit.s(self.qubit_labels[i])
                mat[i] = (mat[i+self.N_ac] + mat[i])
            for j in range(i+1, self.N_ac):
                if mat[j, i] == 1:
                    # self.circuit.cz(self.qubit_labels[j],
                    #                 self.qubit_labels[i])
                    # mat[j] = (mat[i+self.N_ac] + mat[j])
                    # mat[i] = (mat[j+self.N_ac] + mat[i])
                    # arr = mat.toarray()
                    self.cz(mat, j, i)
                    # breakpoint()
                    
                    
        mat.data %= 2
        self.stabilizer = BinaryMatrix(mat)
        self.stages.append(self.stabilizer.bm.copy())
        # breakpoint()
        if self.stabilizer.bm.max() == 2:
            breakpoint()
    
    def eliminate_E(self):
        """Decompose the upper kxk block of Z using lemma 7 of
        ``Improved Simulation of Stabilizer Circuits'' (arXiv version)
        (S_4->S_5 of [1])
        """
        mat = self.stabilizer.bm
        for i in range(self.k):
            # Swap rows i and i+N to get a one on the diagonal
            self.circuit.h(self.qubit_labels[i])
            temp = mat[i].copy()
            mat[i] = mat[i+self.N_ac].copy()
            mat[i+self.N_ac] = temp
            for j in range(i+1, self.k):
                if mat[j, i] == 1:
                    self.circuit.cx(self.qubit_labels[j], self.qubit_labels[i])
                    mat[j] = (mat[i] + mat[j])
                    mat[i+self.N_ac] = (mat[i+self.N_ac] + mat[j + self.N_ac])
            self.circuit.h(self.qubit_labels[i])
            temp = mat[i].copy()
            mat[i] = mat[i+self.N_ac].copy()
            mat[i+self.N_ac] = temp
        
        mat.data %= 2
        M = mat[self.N_ac:, :]
        assert (np.linalg.matrix_rank(M.toarray()) == self.N_ac)
        rows = list(np.arange(2 * self.N_ac))
        cols = list(np.arange(2 * self.N_ac))
        for i in range(self.N_ac):
            if mat[i, i] == 0:
                rows.append(i)
                cols.append(i + self.N_ac)
                self.circuit.s(self.qubit_labels[i])
                mat[i] = (mat[i] + mat[i + self.N_ac])
        mat.data %= 2
        Q = sp.coo_matrix((np.ones_like(np.array(rows)), (rows, cols)))
        # self.left_rotation.append(spla.inv(Q))
        self.stabilizer = BinaryMatrix(mat)
        self.stages.append(self.stabilizer.bm.copy())
        if self.stabilizer.bm.max() == 2:
            breakpoint()

    def eliminate_D(self):
        """Remove the lower k x (N-k) block from Z stabilizer matrix
        (S_6->S_7 and S_7->S_8)
        """
        mat = self.stabilizer.bm
        for i in range(self.k):
            self.circuit.h(self.qubit_labels[i])
            temp = mat[i].copy()
            mat[i] = mat[i+self.N_ac].copy()
            mat[i+self.N_ac] = temp
            for j in range(self.k, self.N_ac):
                if mat[j, i] == 1:
                    self.circuit.cx(self.qubit_labels[j], self.qubit_labels[i])
                    mat[j] = (mat[i] + mat[j])
                    mat[i+self.N_ac] = (mat[i+self.N_ac] + mat[j + self.N_ac])
                    mat.data = mat.data % 2
            self.circuit.h(self.qubit_labels[i])
            temp = mat[i].copy()
            mat[i] = mat[i+self.N_ac].copy()
            mat[i+self.N_ac] = temp
        mat.data = mat.data % 2
        # S_7->S_8, invert the X stabilizers
        M1 = mat[self.N_ac:, :].copy()
        M1inv = BinaryMatrix(M1).inverse()
        M1inv.data %= 2
        self.rotations.append(M1inv.copy())
        self.stabilizer = BinaryMatrix(mat @ M1inv)
        self.stabilizer.bm.data %= 2
        self.stages.append(self.stabilizer.bm.copy())
        if self.stabilizer.bm.max() == 2:
            breakpoint()


    def to_computational_basis(self):
        """Converts S_8 to computational stabilizer
        using single-qubit gates
        """
        
        # rows = np.concatenate([np.arange(2 * self.N_ac), np.arange(self.N_ac)])
        # cols = np.concatenate([np.arange(2 * self.N_ac), self.N_ac + np.arange(self.N_ac)])
        for i in range(self.N_ac):
            self.circuit.s(self.qubit_labels[i])  # zero out the Z diagonal
            self.circuit.h(self.qubit_labels[i])  # swap the X and Z rows
            self.stabilizer.bm[i+self.N_ac, i] = 0
        ind_mask = self.total_stabilizer.bm.toarray().sum(axis=1)
        for i in range(self.N):
            zbit = ind_mask[i]
            xbit = ind_mask[i + self.N]
            if self.mask[i] or (zbit + xbit) == 0:
                continue
            if xbit > 0:
                if zbit > 0:
                    self.circuit.s(i)
                self.circuit.h(i)
                
        # Q = sp.coo_matrix((np.ones_like(rows), (rows, cols)))
        # rows = np.concatenate([np.arange(self.N), self.N + np.arange(self.N)])
        # cols = np.concatenate([self.N + np.arange(self.N), np.arange(self.N)])
        # Q2 = sp.coo_matrix((np.ones_like(rows), (rows, cols)))
        # self.left_rotation.append(spla.inv(Q))
        # self.left_rotation.append(spla.inv(Q2))
        self.stages.append(self.stabilizer.bm.copy())
        if self.stabilizer.bm.max() == 2:
            breakpoint()
    def cz(self, mat, i, j):
        if self.graph is None:
            self.circuit.cz(self.qubit_labels[i],
                            self.qubit_labels[j])
            mat[j] = (mat[i+self.N_ac] + mat[j])
            mat[i] = (mat[j+self.N_ac] + mat[i])
        else:
            qi = self.qubit_labels[i]
            qj = self.qubit_labels[j]
            if (qi, qj) not in self.graph and (qj, qi) not in self.graph:
                raise GraphStateException
        
            self.circuit.cz(qi, qj)
            mat[j] = (mat[i+self.N_ac] + mat[j])
            mat[i] = (mat[j+self.N_ac] + mat[i])



if __name__ == "__main__":
    test_hamiltonian = [
        ("ZZZZ", 1.0),
        ("XXYY", 1.0),
        ("YYXX", 1.0),
        ("IYXI", 1.0),
        ("YIIX", 1.0),
        ("XZZY", 1.0)]
    test = MeasurementUnitary(test_hamiltonian)
    test.initial_reduction()
    test.full_rankify_x()
    test.reduce_x()
    test.add_paulis()
    test.invert_xmat()
    test.diagonalize_s_graph()
    # test.eliminate_E()
    # test.eliminate_D()
    # breakpoint()
    test.to_computational_basis()
    # breakpoint()
    original = test.stages[1]
    recovery = test.get_recovery_matrix()
    # breakpoint()