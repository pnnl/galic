import os
import json
import numpy as np

def make_test_config(name: str,
                     couplings: list,
                     qubit_kws: dict,
                     q1err: float,
                     q2err: float,
                     q1_basis_gates: list,
                     q2_basis_gates: list,
                     q1_duration: dict,
                     q2_duration: dict
                     ):
    nq = max([max(i, j) for i, j in couplings])
    output_dict = dict(name=name, num_qubits=nq)
    output_dict['basis_gates'] = q1_basis_gates + q2_basis_gates
    for attribute, value in qubit_kws.items():
        output_dict[attribute] = dict([(str(i), value) for i in range(nq)])
    output_dict['gate_lens'] = {}
    output_dict['gate_errs'] = {}
    cx_coupling = [f"{i}_{j}" for i, j in couplings]
    output_dict['cx_coupling'] = cx_coupling
    for gate in q1_basis_gates:
        output_dict['gate_lens'] |= dict([(gate + str(i), q1_duration)
                                          for i in range(nq)])
        output_dict['gate_errs'] |= dict([(gate + str(i), q1err)
                                          for i in range(nq)])
    for gate in q2_basis_gates:
        output_dict['gate_lens'] |= dict([(gate + i, q2_duration)
                                          for i in cx_coupling])
        output_dict['gate_errs'] |= dict([(gate + i, q2err)
                                          for i in cx_coupling])
    return output_dict


def load_couplers(pathstr):
    with open(pathstr) as efile:
        elist = json.loads(efile.read())
    return elist


# kwargs = dict(
#     qubit_kws=dict(
#                     T1=3e-4,
#                     T2=1.5e-4,
#                     freq=4.5e9,
#                     readout_length=1.25e-6,
#                     prob_meas0_prep1=0.02,
#                     prob_meas1_prep0=0.02),
#     q1err=1e-4,
#     q2err=7.9e-3,
#     q1_duration=5e-8,
#     q2_duration=5e-7,
#     q1_basis_gates=['rz', 'sx', 'x', 'id'],
#     q2_basis_gates=['cx']
# )
kwargs = dict(
    qubit_kws=dict(
                    T1=250e-6,
                    T2=110e-6,
                    freq=4.5e9,
                    readout_length=1.25e-6,
                    prob_meas0_prep1=0.01,
                    prob_meas1_prep0=0.01),
    q1err=1e-4,
    q2err=1e-2,
    q1_duration=1e-8,
    q2_duration=1e-7,
    q1_basis_gates=['rz', 'sx', 'x', 'id'],
    q2_basis_gates=['cx']
)
filedir = os.path.dirname(os.path.dirname(__file__))
backend_dir = os.path.join(filedir, 'test_backends')
config_dir = os.path.join(filedir, 'test_configs')
basic_config_info = {
    "PRINT_SIM_TRACE": False,
    "ENABLE_FUSION": True,
    "ENABLE_NOISE": True,
    "ENABLE_TENSOR_CORE": True,
    "DEVICE_CONFIG_PATH": f"{backend_dir}/",
    # "DEVICE_CONFIG_FILE": "dummy_ibmq15"
}


if __name__ == '__main__':
    filedir = os.path.dirname(os.path.dirname(__file__))
    edgedir = os.path.join(filedir, 'test_edgelists')
    for edgefile in ['complete.json', 'ibmq_kyoto_edgelist.json']:
        for q2err in [0.0, 1e-2, 1e-3, 1e-4]:
            name = edgefile.replace('.json', f'_backend_{q2err:.1e}')
            configpath = edgefile.replace('.json', f'_config_{q2err:.1e}.json')
            config = basic_config_info | {'DEVICE_CONFIG_FILE': name}
            elist = load_couplers(os.path.join(edgedir, edgefile))
            kwargs_i = kwargs.copy()
            kwargs_i['qubit_kws'] = kwargs['qubit_kws'].copy()
            if q2err == 0:
                kwargs_i['q2err'] = 0
                kwargs_i['q1err'] = 0
                kwargs_i['qubit_kws']['T1'] = 0
                kwargs_i['qubit_kws']['T2'] = 0
                kwargs_i['qubit_kws']['prob_meas0_prep1'] = 0
                kwargs_i['qubit_kws']['prob_meas1_prep0'] = 0
            else:
                factor = np.log10(q2err) / np.log10(0.01)
                kwargs_i['q2err'] = q2err
                kwargs_i['q1err'] /= (10 ** (factor - 1))
                kwargs_i['qubit_kws']['T1'] *= (np.log(10)** (factor - 1))
                kwargs_i['qubit_kws']['T2'] *= (np.log(10)** (factor - 1))
                kwargs_i['qubit_kws']['prob_meas0_prep1'] /= (10 ** (factor - 1))
                kwargs_i['qubit_kws']['prob_meas1_prep0'] /= (10 ** (factor - 1))
            backend_dict = make_test_config(name, elist, **kwargs_i)
            with open(f'{backend_dir}/{name + ".json"}', 'w') as configfile:
                configfile.write(json.dumps(backend_dict, indent=4))
            with open(f'{config_dir}/{configpath}', 'w') as configfile:
                configfile.write(json.dumps(config, indent=4))
            