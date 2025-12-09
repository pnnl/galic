import re
import pickle
from qiskit import qasm2, qasm3, QuantumCircuit 
import json

pattern = re.compile(r'\(([\d\.e\+-]+),\s*([\d\.e\+-]+)\)([XYIZ]+)')


def read_observables(obspath: str):
    result = []
    if '.hamil' in obspath:
        result_i = []
        with open(obspath) as infile:
            for line in infile:
                args = pattern.findall(line)
                if args == []:
                    continue
                real, imag, pauli = args[0]
                coeff = complex(float(real), float(imag))
                result_i.append((pauli, coeff))
        result = [(-1, result_i)]
    elif '.pkl' in obspath:
        with open(obspath, 'rb') as infile:
            result = pickle.load(infile)
    return result


def read_edgelist(edgepath: str):
    with open(edgepath) as infile:
        return json.load(infile)
    

def read_circuit(circpath: str, qasm_version: int):
    if qasm_version == 2:
        with open(circpath) as infile:
            return qasm2.loads(infile.read(), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    elif qasm_version == 3:
        with open(circpath) as infile:
            return qasm3.loads(infile.read())
    else:
        print(f"Unrecognized OpenQASM Version {qasm_version}")
        assert (False)