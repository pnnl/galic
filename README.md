> [!IMPORTANT]
> This repository has been archived and is no longer maintained.
> The code is provided for historical reference and may contain unpatched or unknown vulnerabilities.
> It should not be used in production systems.

# Experiment and Plot Reproduction Code for "GALIC: Hybrid Multi-Qubitwise Pauli Grouping for Quantum Computing Measurement"

## Visualizations
Circuit and commuting graph visualizations were generated using `experiments/commuting_vis.ipynb`. Utilities to perform sorted insertion grouping and generate measurement circuits are contained in `experiments/group_vqa`. Additional experimental utilities for graph sampling and generation can be found in `experiments/experiment_utils`.

Code to produce the fidelity and bias plots, along with the tables shown in Sec.4, can be found in `analysis`.

## Experiments

The fidelity, bias, and sample variance results shown in Sec. 4 can be found in `data/fidelity_bias_data.csv`, and can be reproduced by running `python experiments/bias_test.py`, which will output CSV-formatted files to the current working directory. 

`experiments/ibm_backend_experiments.ipynb` was used for launching and plotting IBM Hartree-Fock experiments, and the associated data is stored in `data/summary_kyoto_data.pkl`. The notebook contains the relevant code to generate plots shown in Sec. 4.

Design space exploration simulations were conducted using `experiments/topology_noise_variance.py` and `experiments/topology_noise_bias.py`. The Fermionic-ADAPT and Qubit-ADAPT circuits used for bias testing were generated using `experiments/qubit_adapt.ipynb` can be found in `experiments/optimized` with the H6 hamiltonian operator at `experiments/hamiltonians/pauli_h6_jw_1.0_hex.pkl`.

## Authors and Developers

- Matt Burns, University of Rochester and Pacific Northwest National Laboratory
- Ang Li, Pacific Northwest National Laboratory
- Chenxu Liu, Pacific Northwest National Laboratory

## Reference

Matthew X Burns, Chenxu Liu, Samuel Stein, Bo Peng, Karol Kowalski and Ang Li, “GALIC: hybrid multi-qubitwise pauli grouping for quantum computing measurement”, Quantum Sci. Technol. 10 015054, 2025 
