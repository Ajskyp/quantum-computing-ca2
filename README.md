# Introduction to Quantum Computing - CA2 Term Work

Semester III, Department of Computer Engineering, DBATU.

| Experiment | Notebook |
|---|---|
| 1. Single-qubit computing | [Experiment_1_Single_Qubit.ipynb](Experiment_1_Single_Qubit.ipynb) |
| 2. Multi-qubit computing | [Experiment_2_Multi_Qubit.ipynb](Experiment_2_Multi_Qubit.ipynb) |

Both notebooks use Python, Qiskit, Matplotlib and the ideal `AerSimulator` with 1,024 shots per setting.

## Run locally
```
pip install -r requirements.txt
jupyter notebook
```
`build.py` generates the notebooks; the GitHub Action in `.github/workflows` executes them and stores the outputs and plots.
