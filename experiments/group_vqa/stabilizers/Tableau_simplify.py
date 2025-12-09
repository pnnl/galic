import numpy as np
import scipy.sparse as sparse
import qiskit as qk
from qiskit.circuit import QuantumCircuit
from group_vqa.stabilizers.BinaryMatrix import BinaryMatrix as BM
#from .BinaryMatrix import BinaryMatrix as BM
from sympy import Matrix

#OPERATOR_CONST = ['I','Z','X','Y']
OPERATOR_CONST = {0:'I',1:'Z',2:'X',3:'Y','I':0,'Z':1,'X':2,'Y':3,'i':0,'z':1,'x':2,'y':3}
ANTI_SYM_TENSOR = {(1,2):0, (2,3):0,(3,1):0,(2,1):1,(3,2):1,(1,3):1}
SINGLE_GATE_SET = set({'X','x','Y','y','Z','z','H','h','S','s'})
TWO_GATE_SET = set({'cnot','CNOT','CZ','cz','SWAP','swap'})

class Tableau_Phaseless:
    '''This Tableau class does not track the sign change'''
    def __init__(self, tab):
        ## dimensional check:
        ##   the last bit should be to track the phase of the corresponding stabilizer operator, so column number must be even
        ## 
        self.tableau = sparse.csr_matrix(tab)
        row_number, col_number = self.tableau.shape
        # Quantum measurement circuit
        self.circuit = QuantumCircuit(col_number//2, col_number//2)
        if col_number%2 != 0:
            raise ValueError('The input tableau dimension is incorrect. Each row should be odd.')
        
        self.qubits = col_number // 2
        self.stab_counts = row_number
        
        self.shape = self.tableau.shape
        
        return
    
    def tab(self):
        '''
        This function gives the tableau matrix with the phase bits
        Return: 
        -------
        tableau: sparse.csr_matrix
            sparse matrix for the tableau (with the phase bit)
            Dimension [s x (2n)], where s -> stabilizer counts, n -> qubit number
        '''
        return self.tableau
    
    def stabilizers(self):
        '''
        This function is same as self.tab
        '''
        return self.tableau
   
    def get_index(self,row = None, input_stab = None):
        '''
        This function calculate the index matrix for the stabilizer, (0:I, 1:X, etc.)
        we assign each single-qubit Pauli operator an index, which is given in the order of OPERATOR_CONST
        Parameters:
        -----------
        row: int/None
            the row number in the current instance that we want to convert to index representation
        input_stab: array/Tableau_Phaseless
            the input stabilizer that are going to be converted
        
        Returns:
        --------
        index_mtx: array
            the index matrix of the stabilizer
        
        Note:
        -----
        if no input is given, the function calcualte the index representation of the tableau of the current instance
        if both row and input_stab are given, only row input will be processed.
        '''
        if row is None and input_stab is None:
            stab = self.stabilizers()
            x_part = stab[:,:self.qubits]
            z_part = stab[:,self.qubits:]
            
            index_mtx = x_part * 2 + z_part
            return index_mtx
        elif input_stab is None:
            try:
                row = int(row)
            except:
                raise TypeError("get_index row number needs to be integer.")
            
            stab = self.tableau[row,:self.qubits] * 2 + self.tableau[row,self.qubits]
            return stab
        else:
            in_stab = sparse.csr_matrix(input_stab)
            if in_stab.shape[1] % 2 == 1:
                print("Input stab with phase bit")
                in_stab = in_stab[:,:-1]
            else:
                print("Input stab without phase bit")
            
            bits = in_stab.shape[1] // 2
            
            x_part = in_stab[:,:bits]
            z_part = in_stab[:,bits:]
            
            index_mtx = x_part * 2 + z_part
            return index_mtx
        
    def readout(self,row):
        '''
        This function gives a readout output (+/- Pauli operators for each bits) of a certain row of the stabilier 
        Parameters:
        -----------
        row: int
            the integer number for the row that want to read out in the tableau
        Return:
        -------
        str_out: str
            string that contains the sign and Pauli operators for each bits
        '''
        try:
            row = int(row)
        except:
            raise TypeError('readout need an integer row number.')
        row_tab_index = self.tableau[row,:self.qubits] * 2 + self.tableau[row,self.qubits:]
        row_tab_index = row_tab_index.toarray().flatten()
        
        row_tab_index_str = [OPERATOR_CONST[x] for x in row_tab_index]
        
        str_out = ''.join(row_tab_index_str)
        return str_out
    
    def __str__(self):
        '''
        Print the qubit number.
        Print the Pauli operators for each bits
        '''
        row = self.tableau.shape[0]
        str_out = '-'*max(self.qubits,30)+'\n'
        str_out += 'Qubit number: '+str(self.qubits)+'\n'
        str_out += 'Stabilizer count: '+str(row) + '\n'
        str_out += 'Stabilizers: \n'
        
        for i in range(0,row):
            str_out += self.readout(i)
            str_out += '\n'
        str_out += '-'*max(self.qubits,30)+'\n'
        
        return str_out

    def __repr__(self):
        return self.__str__()
    
    def __getitem__(self,i,j=None):
        if j is None:
            return self.tableau[i]
        else:
            return self.tableau[i,j]
    
    @staticmethod
    def convert_back(string_in):
        '''
        This function convert a string of Pauli Gates, to stabilizer formalism
        Parameters:
        -----------
        string_in:  str
            The string of Pauli Gates to convert to the tableau formalism
        Returns:
        --------
        out_stab: array
            The stabilizer for output
        Raises:
        -------
        TypeError:
            When the input is neither a string, nor a list of string (list or ndarray).
        Note:
        -----
        (1) The input string can be in upper or lower letters
        (2) The input can also be a list of string. The output will be a list of Tableau instances for each line
        '''
        if isinstance(string_in,str):
            ## consider the first char, if it is a sign character
            gates = string_in
            try:
                index_list = [OPERATOR_CONST[x] for x in gates]
            except KeyError:
                raise KeyError('Input string needs to be only { X, Y, Z, I }.')
            
            index_list = np.array(index_list)
            tab = np.zeros(len(index_list)*2)
            tab[:len(index_list)] = index_list//2
            tab[len(index_list):] = index_list%2
            tab = tab.astype(int)

            out_tab = Tableau_Phaseless(tab)
            return out_tab

        elif isinstance(string_in,list) or isinstance(string_in,np.ndarray):
            out_tab_list = []
            for string in string_in:
                out_tab_list.append(Tableau_Phaseless.convert_back(string))
                print(out_tab_list, string)
            return out_tab_list
        else:
            raise TypeError('The input type can only be string, list, ndarray.')

    @staticmethod
    def binary_add(mtx1,mtx2):
        '''
        This function provide a general method for adding two sparse matrix togather in mod 2
        '''
        mtx1 = sparse.csr_matrix(mtx1)
        mtx2 = sparse.csr_matrix(mtx2)
        
        mtx3 = mtx1 + mtx2
        mtx3.data = mtx3.data % 2
        mtx3.eliminate_zeros()
        
        return mtx3
    
    @staticmethod
    def tab_add(line1,line2,index_1 = None, index_2 = None, output_format='s'):
        '''
        This function provide a general method for adding two stabilizers' tableau representation togather

        Parameters:
        -----------
        line1, line2: array
            two lines of stabilizers (with phase)
        index_1, index_2 : array
            The index vector for the given two lines. These two inputs can be omitted.
        output_format: str 's'/'n'
            's' for sparse array stabilizer expression; 'n' for normal (dense list)
        Returns:
        --------
        new_stab_vector: array
            the new stabilizer vector
        
        Note:
        -----
        1). If the index_1 and index_2 are given, the correctness of these two inputs are not checked by the function!
            So be sure you are using the authentic index matrices.
        2). There is no dimension check in the function.
            We automatically assume that both the inputs are in the stabilizer (with phase) convension.
            If the given dimension does not match (2nd dimension is not odd), it may cause unexpected results
        3). We assume both inputs are in sparse matrix type
        '''
        line1 = sparse.csr_matrix(line1)
        line2 = sparse.csr_matrix(line2)
        
        bits = line1.shape[1] // 2
        
        stab1 = line1
        stab2 = line2
        
        if index_1 is None:
            index_1 = line1[0,:bits] * 2 + line1[0,bits:]
        if index_2 is None:
            index_2 = line2[0,:bits] * 2 + line2[0,bits:]

        stab3 = stab1 + stab2
        stab3.data = stab3.data % 2
        stab3.eliminate_zeros()
        
        #new_stab_vect = sparse.bmat([[stab3,sparse.csr_matrix(new_sign)]])
        new_stab_vect = stab3

        if output_format == 's':
            return new_stab_vect.tocsr()
        elif output_format == 'n':
            return new_stab_vect.todense()
    
    @staticmethod
    def commute(line1,line2):
        '''
        This function tests the commutation relation of two stabilizers given.
        Parameters:
        -----------
        line1, line2: array
            input tableau of two stabilizers with phase bits
        Returns:
        --------
        commute: Bool
            whether the two Pauli terms commute.
        Raises:
        -------
        ValueError:
            When the two lines have different sizes.
        '''
        
        line1 = sparse.csr_matrix(line1)
        line2 = sparse.csr_matrix(line2)
        
        ## test length of the two tableau
        if line1.shape[1] != line2.shape[1]:
            raise ValueError("The input stabilizers have different qubit size.")
        
        stab1 = line1
        stab2 = line2
        
        bits = stab1.shape[1] // 2
        
        imtx = sparse.eye(bits)
        gamma_mtx = sparse.bmat([[None,imtx],[imtx,None]])
        
        res = stab1.dot(gamma_mtx).dot(stab2.T)[0,0]
        res = res % 2
        if res == 0:
            return True
        else:
            return False
        
    def row_permute(self,indices):
        '''
        permute the rows of the tableau based on the indices list given.
        new position: [0, 1, 2, ...]
        old position: [i, j, k, ...]
        old row i -> new row 0
        
        Input:
            indices:    the indices list for row permutation.
        Output:
            None:       the function changes the self.tableau
        '''
        self.tableau = self.tableau.tocoo()
        row_index = np.array([indices[x] for x in self.tableau.row])
        #print(self.tableau.row)
        #print(row_index)
        self.tableau.row = row_index
        #print(self.tableau.row)
        self.tableau = self.tableau.tocsr()
        return
    
    def row_insert(self,i,j,doc_file = None):
        '''
        Insert the i-th row to the original j-th row position.
        Need i>j, while i < total rows
        Input:
            i:          the row index that are waiting for insertion
            j:          the row index for the insertion place
            doc_file:   the recording document file name.
        Output:
            None:       The function changes self.tableau
        Exception:
            ValueError: if the row index is invalid
        '''
        total_row = self.tableau.shape[0]
        
        if i>=total_row:
            raise ValueError("The inserted row index is out of range.")
        if i<j:
            raise ValueError("The inserted row index is before the insertion place.")
        
        if i==j:
            return
        
        ind1 = list(range(0,j)) + list(range(j+1,i+1))
        ind1.append(j)
        ind1 = ind1 + list(range(i+1,total_row))
        #print(ind1)
        self.row_permute(ind1)
        
        if doc_file is None:
            return
        else:
            with open(doc_file,'a') as fout:
                fout.write('Line insertion:\t'+str(i)+'\t'+str(j)+'\n')
            return
    
    def search_nonzero_rows(self,i,start_row = 0, final_row = -1):
        '''
        This function is to select the rows that are nonzero for a specific column index i
        return the row indices that are zero and row indices that are nonzero
        The slice range [start_row:final_row] (the final row index is excluded.)
        Input:
            i:          the column index for seaching nonzero rows
            start_row:  the starting rows to search, default 0
            final_row:  the final rows that finish the search, default -1
        Output:
            [zeros, ones]
            zeros:      the indices for the rows that column i element is 0
            ones:       the indices for the rows that column i element is 1
        '''
        total_col = self.tableau.shape[1]
        
        if final_row ==-1:
            final_row = self.tableau.shape[0]
        
        if i >= total_col:
            raise ValueError("The column index is out of range.")
        
        column = np.array(self.tableau.tocsc().getcol(i).todense()).flatten()
        
        column = column[start_row:final_row]
        
        #print(column)
        
        zeros = np.where(column == 0)[0] + start_row
        ones = np.where(column == 1)[0] + start_row
        return [zeros, ones]
        
    def _reduce_down(self,column_indices,doc_file = None):
        '''
        This is a helper function for the reduction function.
        The given input column_indices are the columns we are going to calcualtion.
        This helper function use the first row, to add to the other rows.
        '''
        mtx = self.tableau.tolil()
        
        j0 = column_indices[0]
        
        for j in column_indices[1:]:
            ########
            # DEBUG CODE
            # print('j,j0',j,j0)
            # print('mtx[j] = ',mtx[j].todense())
            # print('mtx[j0] = ',mtx[j0].todense())
            ########
            res = Tableau_Phaseless.tab_add(mtx[j0],mtx[j])
            if res.count_nonzero() == 0:
                mtx[j,:]=0
            else:
                mtx[j] = res.copy()
            ########
            # DEBUG CODE
            #print('tab_add = ',Tableau.tab_add(mtx[j0],mtx[j]),' type:',type(Tableau.tab_add(mtx[j0],mtx[j])))
            #print('mtx[j+j0] = ',mtx[j].todense())
        
        #print('mtx = ',mtx.todense())
        #########
        self.tableau = mtx.tocsr()
        #print('self = ',self.tableau.todense())
        self.tableau.eliminate_zeros()
        if doc_file is None:
            return
        else:
            with open(doc_file,'a') as fout:
                col_write = ' '.join([str(x) for x in column_indices[1:]])
                fout.write('Reduce down:\t'+str(j0)+'\t'+col_write+'\n')
            return
        
    
    def _reduce_up(self,column_indices,doc_file = None):
        '''
        This is a helper function for the reduction function.
        The given input column_indices are the columns we are going to calcualtion.
        This helper function use the last row, to add to the other rows.
        '''
        mtx = self.tableau.tolil()
        
        j0 = column_indices[-1]
        
        for j in column_indices[:-1]:
            res = Tableau_Phaseless.tab_add(mtx[j0],mtx[j])
            if res.count_nonzero() == 0:
                mtx[j,:]=0
            else:
                mtx[j] = res.copy()
        
        self.tableau = mtx.tocsr()
        self.tableau.eliminate_zeros()
        
        if doc_file is None:
            return
        else:
            with open(doc_file,'a') as fout:
                col_write = ' '.join([str(x) for x in column_indices[:-1]])
                fout.write('Reduce up:\t'+str(j0)+'\t'+col_write+'\n')
            return
        
    def reduction(self,doc_file = None, qubit_exchange = True):
        '''
        This function is to perform the Gaussian reduction to the matrix.
        Here we do allow column exchange.
        
        Do the Gaussian reduction on the tableau matrix
        We will try to simplify the matrix in the form:
            [[I, A | B, C],
             [0, 0 | D, E]]
            where I is an Identity matrix.
        
        Input:
            None
        Output:
            None: the function will change the self.tableau
        '''
        row_pointer = 0      ## current row position
        column_pointer = 0   ## current column position
        
        for column_pointer in range(0,self.tableau.shape[1]):
            #print(row_pointer)
            _,ones = self.search_nonzero_rows(column_pointer,start_row = row_pointer)
            ## group the rest of the rows by either the column == 1 or not
            if len(ones) == 0:
                ## there is no rows that has "1" on "column_pointer" column position
                ## we skip this column and do nothing
                continue
            else: 
                #print('reduce down ones:',ones)
                self._reduce_down(ones, doc_file)    ## make sure the row: ones[0] is the only row that have a 1 on the "column_pointer" column position
                self.row_insert(ones[0],row_pointer,doc_file)  ## insert this row to the current row_pointer pointed rows

                row_pointer += 1
                
                #print(self.tableau.todense())
                
                ## following: we try to use this new row, to elimitate the previous rows that has one on this working column
                _, ones_up = self.search_nonzero_rows(column_pointer,final_row = row_pointer)
                self._reduce_up(ones_up,doc_file)
                
                #print(self.tableau.todense())
                
                self.tableau.eliminate_zeros()
                
                ## if we are working on the last row, we are done
                if row_pointer == self.tableau.shape[0]:
                    break
        if qubit_exchange:
            self._qubit_relabel(doc_file)
        return

    def merge(self,new_stab):
        '''
        Merge two systems into one. The new system is initilized by the stabilizer (1D) "new_stab"
        The dimension of the input stabilizer will be checked.
            If the input stabilzer has more than one line (stabilizer_count > 1), a ValueError will be raised. 
        We require the input new_stab is an instance of Tableau group.
            If not, it will be converted to a Tableau class.
        
        We add the input tableau to the end of the system
        e.g., the current tableau [x|z], the new stabilizer [x1|z1]
            the resulting tableau after the merge [x x1 | z z1 | sign]
        Input:
            new_stab: the new stabilizers which determine the state for the new qubits to be added in
        Output:
            new_matrix: a new Tableau instance include the merged new qubits.
        Exception:
            ValueError: If the input Tableau has more than one stabilizers.
        '''
        stabs = self.stabilizers()
        stabs = stabs.tolil()
        stabs_x = stabs[:,:self.qubits]
        stabs_z = stabs[:,self.qubits:]
        
        ## Check if the input stabilizer is in Tableau class, if not, convert it.
        if not isinstance(new_stab,Tableau_Phaseless):
            new_stab = Tableau_Phaseless(new_stab)
        
        ## Check the number of the input stabilizers,
        ## if more than one, raise a ValueError
        if new_stab.stab_counts > 1:
            raise ValueError("The merge function cannot more than one stabilizers as the input.")

        new_stab_vec = new_stab.stabilizers()
        new_stab_vec = new_stab_vec.tolil()
        
        new_stab_x = new_stab_vec[0,:new_stab.qubits]
        new_stab_z = new_stab_vec[0,new_stab.qubits:]
        
        const_i = np.full((self.stab_counts),1)
        
        #print(new_stab_vec,const_i,new_stab_x.todense())
        
        new_x = sparse.kron(const_i,new_stab_x).reshape(self.stab_counts,new_stab.qubits)
        #new_x.data = new_x.data%2
        
        new_z = sparse.kron(const_i,new_stab_z).reshape(self.stab_counts,new_stab.qubits)
        #new_z.data = new_z.data%2

        #sparse.bmat([[stabs_x,new_x,stabs_z,new_z]])
        
        new_matrix = sparse.bmat([[stabs_x,new_x,stabs_z,new_z]])
        new_matrix.eliminate_zeros()
        new_matrix = new_matrix.astype(int)
        
        return Tableau_Phaseless(new_matrix)
    


    def is_commute(self,stab_in):
        '''
        This function calculate whether the given stabilizer(s) commute with the current tableau 
        Will give a list of binary values,  0 -> commute
                                            1 -> anti-commute
        The first dimension corresponds to the input stabilizer(s)
        The second dimension corresponds to the self stabilizers
                                            
        Input:
            stab_in: this is the stabilizer(s) input, which is to determine the commutation relation with the current tableau
                If the stab_in is a Tableau class instance, we directly calculate the commutation relation
                If the stab_in is not a Tableau instance, it will be converted into Tableau instance at first.
        Output:
            commute_relation: the resulting commutation relation, 0 -> commute, 1 -> anti-commute
        Note:
            If the two tableaus have different qubit numbers, the smaller tableau will be extended by appending extra I's.
            A warning will be printed to terminal.
        '''
        
        if not isinstance(stab_in,Tableau_Phaseless):
            stab_in = Tableau_Phaseless(stab_in)
        
        if stab_in.qubits != self.qubits:
            print("Warning: The two stablizers do not have the same qubit numbers.")
            qubit_diff = abs(self.qubits - stab_in.qubits)
            const_0 = np.full(qubit_diff*2 + 1, 0)          ## extra I's
            if stab_in.qubits < self.qubits:
                ## The input stab has smaller qubit number
                ## We need to fill in extra I's to the input stabilizer
                stab_in_new = stab_in.merge(const_0)            ## fill in the extra I's to stab_in
                stab2 = stab_in_new.stabilizers()               ## get the stablizers
                stab1 = self.stabilizers()
                qubit_num = self.qubits
            else:
                ## The input stabilizers have larger qubit number
                ## need to fill in the self stabilizer
                self_new = self.merge(const_0)                  ## fill in the extra I's to stab_in
                stab1 = self_new.stabilizers()                  ## get the stablizers for the new self instance
                stab2 = stab_in.stabilizers()
                qubit_num = stab_in.qubits
        else:
            ## the two stabilizers has the same number of qubits
            stab1 = self.stabilizers()
            stab2 = stab_in.stabilizers()
            qubit_num = self.qubits
            # print('stab1: ', stab1.shape)
            # print('stab2: ', stab2.shape)
        
        ## Construct the intertwine matrix (gamma) for inner product
        ## gamma = [[0 | I],
        ##          [I | 0]]
        qubit_I_mtx = sparse.eye(qubit_num)
        gamma = sparse.bmat([[None,qubit_I_mtx],[qubit_I_mtx,None]]).tocsr()
        ##print('gamma: ', gamma.shape)

        commute_relation = sparse.coo_matrix(stab2.dot(gamma).dot(stab1.T)).astype(int)
        commute_relation.data = commute_relation.data % 2 
        return commute_relation

    def append(self, stab_in, doc_file = None):
        '''
        This function append a new stabilizer into the tableau.
        The new stabilizer(s) needs to commute with all the stabilizers inside the system
        The new stabilizers are required to have the same qubit number as the tableau qubit number
        Input:
            stab_in:    The stabilizer(s) that will be appended into the Tableau
        Output:
            None:       self.tableau will be changed
        Exception:
            ValueError: if the input stabilizer does not have the same qubit number
                        if the input stab_in cannot be converted into Tableau class instance
        '''
        ## check the new line dimensions:
        if not isinstance(stab_in,Tableau_Phaseless):
            stab_in = Tableau_Phaseless(stab_in)
        
        ## Check the qubit number of the input stabilizer(s)
        if stab_in.qubits != self.qubits:
            raise ValueError("Tableau.append function requires the input stabilizers have the same qubit numbers.")
        
        ## deal the case that there is only one stabilizer as the input
        commutation_stabilizers = []
        comm_pos = []
        for i in range(0,stab_in.stab_counts):
            commutation = self.is_commute(stab_in[i])      ## calculate the commutation relation between the current insert line (measurement) 
                                                        ## with all the stabilizer in the Tableau
            commutation = commutation.toarray().flatten()

            if not any(commutation.astype(bool)):
                ## this means it commutes with all the stabilizers inside the Tableau
                ## we will append the stabilizer into the commutation_stabilizers list
                commutation_stabilizers.append(stab_in[i].tocoo())
                comm_pos.append(i)
        
        ## append all the commutated stablizers (inside commutation_stabilizers list)
        mtx = self.tableau.tocoo()
        row = list(mtx.row)
        col = list(mtx.col)
        elem = list(mtx.data)

        row0 = self.stab_counts
        for i in range(0,len(commutation_stabilizers)):
            row += [i+row0]*commutation_stabilizers[i].count_nonzero()
            col += list(commutation_stabilizers[i].col)
            elem += list(commutation_stabilizers[i].data)
        
        size = (len(commutation_stabilizers)+row0,self.qubits*2)

        new_mtx = sparse.csr_matrix((elem,(row,col)), shape=size)
        self.tableau = new_mtx
        self.stab_counts = size[0]

        if not (doc_file is None):                       ## record the action
            with open(doc_file,'a') as fout:
                output_text = 'Append Action: \n'
                for i in range(0,len(comm_pos)):
                    output_text += 'Append: ' + '\t' + stab_in.readout(i) + '\n'
                fout.write(output_text)
        return

    def permute_qubits(self,indices,doc_file = None):
        '''
        permute the qubits (relabel the qubits) of the tableau based on the indices list given.
        new position: [0, 1, 2, ...]
        old position: [i, j, k, ...]
        old qubit i -> new qubit 0

        Input:
            indices: the new qubit index for qubit permuting
        Output:
            None, will change the current instance
        
        Note:
            (1) the index list will be checked. If the list length does not match the qubit number, a TypeError will be raised.
        '''
        if len(indices) != self.qubits:
            raise TypeError('The permutation list does not match the qubit number.')

        new_index = np.zeros(2*self.qubits)
        new_index[:self.qubits] = indices
        new_index[self.qubits:] = np.array(indices) + self.qubits

        self.tableau = self.tableau.tocoo()
        col_index = np.array([new_index[x] for x in self.tableau.col])
        #print(self.tableau.row)
        #print(row_index)
        self.tableau.col = col_index
        #print(self.tableau.row)
        self.tableau = self.tableau.tocsr()

        if not doc_file is None:
            with open(doc_file,'a') as fout:
                output_text = 'Qubit Permute: \t'
                output_text += ' '.join([str(x) for x in indices])
                output_text += '\n'
                fout.write(output_text)
        return
    
    def _qubit_relabel(self, doc_file = None):
        '''
        This function is to relabel the qubits, to make sure the tableau is in the form of
        [[I  A | B C]
         [0  0 | D E]]
        where I has the maximum dimension.
        '''
        qubit_index = np.zeros(self.qubits)
        x_mtx = self.tableau.tolil()[:,:self.qubits]
        x_mtx = x_mtx.tocsr()
        x_mtx.eliminate_zeros()

        filled_set = set({})
        for j in range(0,self.stab_counts):
            col = x_mtx[j].nonzero()[1]
            # print('j',j)
            if len(col) == 0:
                j -= 1
                break
            else:
                qubit_index[col[0]] = j
                filled_set.add(col[0])
        
        # print('index: ',qubit_index)

        for i in range(0,self.qubits):
            if i in filled_set:
                continue
            else:
                # print('j',j)
                j+=1
                qubit_index[i] = j
        
        # print('index: ',qubit_index)
        self.permute_qubits(qubit_index,doc_file)
        return
    
    def qubit_exchange(self,i,j,doc_file = None):
        '''
        This function exchange the labeling of two qubits
        Input:
            i,j:        The indices for qubit exchange
            doc_file:   The file name for documentation the exchange process
        Output:
            None:       The function will change the self.tableau
        Exception:
            IndexError: If the i, j is invalid, an IndexError will be raised
        '''
        if i>= self.qubits or j>= self.qubits:
            raise IndexError('The input indices are out of range.')
        
        self.tableau = self.tableau.tolil()
        self.tableau[:,i], self.tableau[:,j] = self.tableau[:,j], self.tableau[:,i]     ## exchange X part

        i += self.qubits
        j += self.qubits

        self.tableau[:,i], self.tableau[:,j] = self.tableau[:,j], self.tableau[:,i]     ## exchange Z part

        self.tableau = self.tableau.tocsr()
        return
    def check_commute(self):

        stab1 = self.stabilizers()

        ## Construct the intertwine matrix (gamma) for inner product
        ## gamma = [[0 | I],
        ##          [I | 0]]
        qubit_I_mtx = sparse.eye(stab1.shape[1] // 2)
        gamma = sparse.bmat([[None,qubit_I_mtx],[qubit_I_mtx,None]]).tocsr()
        ##print('gamma: ', gamma.shape)

        commute_relation = sparse.coo_matrix(stab1.dot(gamma).dot(stab1.T)).astype(int)
        commute_relation.data = commute_relation.data % 2 
        return commute_relation
    def _count_nonzero_lines(self, mtx = None):
        '''
        This function count the nonzero lines.
        We assume the tableau has already been reduced.
        Input:
            mtx:            the tableau for the stabilizers
                            If the mtx is None, use self.tableau
        Output:
            line_count:     The number of lines that are not zero (or nontrivial stabilizers)
        '''
        if mtx is None:
            mtx = self.stabilizers()
        mtx = mtx.tocsr()
        mtx.eliminate_zeros()
        row_index = self.stab_counts-1

        while row_index >= 0 and len(mtx[row_index].data) == 0:
            row_index -= 1
        
        return row_index + 1

    def remove_empty_line(self, reduce = False):
        '''
        This function removes the empty lines inside the Tableau
        Input:
            reduce:     whether the tableau needs to be reduced at first, default is False
        Output:
            new_tab:    The new tableau in Tableau class
        
        Note:
            If reduce == False, no reduction process has been done in this function.
            If the self.tableau has not been reduced before, the removal process may not be complete.
        '''

        if reduce:
            self.reduction()
        
        rows = self._count_nonzero_lines()
        new_tab_mtx = self.tableau[:rows]
        new_tab = Tableau_Phaseless(new_tab_mtx)

        return new_tab
    
    def gates1(self,gate_name,i):
        '''
        This function perform single-qubit gate on the qubit.
        Input:
            gate_name:  The gate name for the single qubit gate
                        gate name should be: [X, Y, Z, H, S] (case insensitive)
            i:          The index for the qubit that needs to perform the single-qubit gate
        Output:
            None:       This will change the self.tableau
        Exception:
            ValueError: If the gate name is invalid, a ValueError will be raised.
            IndexError: If the qubit number is out of the possible qubit number
        '''
        if not gate_name in SINGLE_GATE_SET:
            raise ValueError('The gate operation is invalide.')
            
        if i >= self.qubits:
            raise IndexError('The qubit index is out of range.')

        mtx = self.tableau.tolil()
        if gate_name == 'h' or gate_name == 'H':
            ## Hadamard gate:
            ##      X -> Z
            ##      Z -> X
            ##      Y -> -Y
            _ , row_index_x = self.search_nonzero_rows(i)               ## row_index is the ones in the X segment.
            _ , row_index_z = self.search_nonzero_rows(i+self.qubits)   ## row_index is the ones in the Z segment.
            row_index_x = set(row_index_x)
            row_index_z = set(row_index_z)

            ## the following row_index_y is for the row indices that are Y.
            ## the way we do it is: 
            row_index_y = row_index_x.intersection(row_index_z)

            ## exchange X and Z columns, to achive X <->Z, Y -> Y
            mtx[:,i], mtx[:, i+self.qubits] = mtx[:, i+self.qubits], mtx[:, i]

            ## reverse the sign of Y rows
            #for j in row_index_y:
            #    mtx[j,-1] = ~mtx[j,-1]          ## reverse sign
            self.tableau = mtx
            return
        elif gate_name == 's' or gate_name == 'S':
            ## phase gate:
            ##      X -> Y
            ##      Y -> -X
            ##      Z -> Z
            _ , row_index_x = self.search_nonzero_rows(i)               ## row_index is the ones in the X segment.

            for j in row_index_x:
                # if mtx[j,i+self.qubits] == 1:
                #     ## means current stabilizer is Y, not X
                #     ## we need to reverse the sign bit for this stabilizer
                #     mtx[j,-1] = ~mtx[j,-1]
                mtx[j,i+self.qubits] = ~mtx[j,i+self.qubits]        ## exchange X <-> Y for this qubit
            self.tableau = mtx
            return
    
