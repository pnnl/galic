from group_vqa.stabilizers.Tableau_simplify import Tableau_Phaseless
from group_vqa.stabilizers.BinaryMatrix import BinaryMatrix

import scipy.sparse as sparse

def fill_paulis(pauli_strings:list, maxiter=10):
    pauli_stabs = [Tableau_Phaseless.convert_back(p) for p in pauli_strings]
    pauli_tab = pauli_stabs[0]
    for stabs in pauli_stabs[1:]:
        pauli_tab.append(stabs)
    
    ## reduce the pauli_tab to determine the rank
    if pauli_tab.stab_counts == 1:
        print('single Pauli string, no need to fill.')
        return pauli_tab
    # X pauli strings concatenated with Z paulis
    twirling = sparse.bmat([[None, sparse.eye(pauli_tab.qubits)], [sparse.eye(pauli_tab.qubits), None]])
    
    tmat = pauli_tab.reduction(trans_mtx_return=True)
    pauli_tab = pauli_tab.remove_empty_line()
    iter = 0
    while pauli_tab.stab_counts <= pauli_tab.qubits and iter < maxiter:
        if pauli_tab.stab_counts == pauli_tab.qubits:
            return pauli_tab
        else:
            binary_matrix = BinaryMatrix(pauli_tab.stabilizers())
            bm_null, _ = binary_matrix.nullspace()
            bm_null_mtx = sparse.bmat([[bm_null.bm],[bm_null.bm.dot(twirling)]])

        for i in bm_null_mtx.toarray():
            tab_new = Tableau_Phaseless(i)
            # Check if the term fails to commute
            if pauli_tab.is_commute(tab_new).toarray().any():
                continue
            else:
                pauli_tab.append(tab_new)
                
                pauli_tab.reduction()
                pauli_tab = pauli_tab.remove_empty_line()

                if pauli_tab.stab_counts == pauli_tab.qubits: 
                    return pauli_tab
        iter += 1
    print('not maxed!')
    return pauli_tab

if __name__ == '__main__':
    # print('*'*20 + ' sample ' + '*'*20)
    # pauli_strings = ['XXIXX', 'XIIIX', 'YIIIY', 'ZZZZZ', 'YZZZY', 'ZIIIZ'] 
    # res = fill_paulis(pauli_strings)
    # #res.stabilizers().toarray().T
    # print(res)
    # print('*'*20 + '--------' + '*'*20)

    # print('\n'*2)
    # print('*'*20 + ' sample ' + '*'*20)

    with open('output.txt', 'r') as fin:
        all_data = fin.read()
        all_data = all_data.rstrip()
    
    all_data_lines = all_data.split('\n')
    all_data_lines = [eval(lines) for lines in all_data_lines]

    for i, lines in enumerate(all_data_lines):
        if i%20 == 1:
        #if i == 21:
            #print(lines)
            line_paulis = [l[0] for l in lines]
            #print(line_paulis)
            tab = fill_paulis()
            res = fill_paulis(line_paulis, 20)
            print('Group {:>3d}'.format(i))
            print(res)