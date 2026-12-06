import json
def nb(cells):
    out=[]
    for k,s in cells:
        c={"cell_type":k,"metadata":{},"source":s.strip("\n").splitlines(True)}
        if k=="code": c["outputs"]=[]; c["execution_count"]=None
        out.append(c)
    return {"cells":out,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
M,C="markdown","code"

e1=[
(M,"""# Experiment 1: Single-qubit computing
**Course:** Introduction to Quantum Computing (Semester III, DBATU)  
**Aim:** Prepare, transform, measure, and visualise single-qubit states.

Setup: Python, Qiskit, Matplotlib; ideal simulator (`AerSimulator`, no noise); every circuit starts in |0>; 1,024 shots per measurement setting; an unmeasured copy of each circuit is kept for statevector and Bloch-sphere plots."""),
(C,"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, Pauli
from qiskit.visualization import plot_bloch_vector, plot_histogram
from qiskit_aer import AerSimulator

SHOTS = 1024
backend = AerSimulator()          # ideal (noise-free) simulator"""),
(M,"""## Step 1: Four preparation circuits and predictions
Each circuit starts in |0>. Gates are applied in time order.

| Name | Gates (time order) | Predicted state | Bloch direction | P(0) in Z | P(0) in X |
|---|---|---|---|---|---|
| prep_0 | none | \\|0> | +Z | 1 | 1/2 |
| prep_1 | X | \\|1> | -Z | 0 | 1/2 |
| prep_plus | H | \\|+> = (\\|0>+\\|1>)/sqrt2 | +X | 1/2 | 1 |
| prep_minus | H, Z | \\|-> = (\\|0>-\\|1>)/sqrt2 | -X | 1/2 | 0 |

Reasoning for X readout: H maps |+> to |0> and |-> to |1>, so measuring in the X basis means applying H and then measuring Z (outcome 0 means |+>, outcome 1 means |->). For |0> and |1> the amplitudes have equal magnitude after H, giving 1/2."""),
(C,"""PREPS = {
    "|0>  (no gate)": [],
    "|1>  (X)":       ["x"],
    "|+>  (H)":       ["h"],
    "|->  (H, Z)":    ["h", "z"],
}
PRED = {  # predicted (P0 in Z, P0 in X, Bloch direction)
    "|0>  (no gate)": (1.0, 0.5, "+Z"),
    "|1>  (X)":       (0.0, 0.5, "-Z"),
    "|+>  (H)":       (0.5, 1.0, "+X"),
    "|->  (H, Z)":    (0.5, 0.0, "-X"),
}

def prep_circuit(gates, measure=None):
    \"\"\"Fresh circuit in |0>. measure: None (unmeasured copy), 'Z' or 'X'.\"\"\"
    qc = QuantumCircuit(1, 1 if measure else 0)
    for g in gates:
        getattr(qc, g)(0)
    if measure == "X":
        qc.h(0)                  # rotate X basis onto Z before measuring
    if measure:
        qc.measure(0, 0)
    return qc"""),
(M,"""## Step 2: Circuit diagrams, statevectors and Bloch vectors
The Bloch vector is (<X>, <Y>, <Z>) computed from the statevector."""),
(C,"""bloch = {}
for name, gates in PREPS.items():
    qc = prep_circuit(gates)
    sv = Statevector(qc)
    vec = [float(np.real(sv.expectation_value(Pauli(p)))) for p in "XYZ"]
    bloch[name] = vec
    print(f"=== {name} ===")
    print("Statevector amplitudes [<0|psi>, <1|psi>] =", np.round(sv.data, 4))
    print("Bloch vector (x, y, z) =", np.round(vec, 4), " expected direction:", PRED[name][2])
    display(qc.draw("mpl"))
    plt.close("all")
    display(plot_bloch_vector(vec, title=f"Bloch vector of {name}"))"""),
(M,"""**Relating the Bloch vectors to amplitudes.** For |psi> = a|0> + b|1> the Bloch vector is z = |a|^2 - |b|^2, x = 2 Re(a* b), y = 2 Im(a* b).
* |0>: a=1, b=0 -> (0,0,+1), +Z.
* |1>: a=0, b=1 -> (0,0,-1), -Z.
* |+>: a=b=1/sqrt2 -> x = 2(1/2) = +1, so +X. The amplitudes have the same sign.
* |->: a=1/sqrt2, b=-1/sqrt2 -> x = -1, so -X. Only the sign (relative phase pi) of b differs from |+>."""),
(M,"""## Step 3: Z and X readout (1,024 shots each, fresh circuits)"""),
(C,"""results = {}   # (name, basis) -> counts
for i, (name, gates) in enumerate(PREPS.items()):
    for j, basis in enumerate("ZX"):
        qc = prep_circuit(gates, measure=basis)           # fresh copy for each setting
        job = backend.run(transpile(qc, backend), shots=SHOTS, seed_simulator=100 + 2*i + j)
        results[(name, basis)] = job.result().get_counts()

for basis in "ZX":
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, name in zip(axes, PREPS):
        plot_histogram(results[(name, basis)], ax=ax, bar_labels=True)
        ax.set_title(f"{name}\\n{basis}-basis readout, {SHOTS} shots")
        ax.set_xlabel("Outcome"); ax.set_ylabel("Counts")
        ax.set_ylim(0, SHOTS * 1.1)
    plt.tight_layout(); plt.show()"""),
(M,"""## Predicted versus observed"""),
(C,"""rows = []
for name in PREPS:
    for basis, k in (("Z", 0), ("X", 1)):
        c = results[(name, basis)]
        n0, n1 = c.get("0", 0), c.get("1", 0)
        rows.append({
            "Preparation": name, "Basis": basis,
            "Predicted P(0)": PRED[name][k], "Observed n(0)": n0, "Observed n(1)": n1,
            "Observed freq(0)": round(n0 / SHOTS, 4), "Observed freq(1)": round(n1 / SHOTS, 4),
            "Bloch direction": PRED[name][2],
        })
table = pd.DataFrame(rows)
display(table)
# Deterministic cases must match exactly on an ideal simulator
for r in rows:
    if r["Predicted P(0)"] in (0.0, 1.0):
        assert r["Observed freq(0)"] == r["Predicted P(0)"]"""),
(M,"""## Step 4: Why H and H->Z give similar Z histograms but opposite X outcomes
|+> = (|0>+|1>)/sqrt2 and |-> = (|0>-|1>)/sqrt2 have the same amplitude **magnitudes**, 1/sqrt2 each. Z-basis measurement probabilities are |amplitude|^2, so both give P(0)=P(1)=1/2; the Z gate only changes the **sign** of the |1> amplitude (a relative phase of pi), which disappears when the amplitude is squared. The two Z histograms therefore differ only by random sampling noise (the two counts need not be equal, e.g. 5xx versus 4xx out of 1,024).

**Where the relative phase becomes observable.** The relative phase is invisible in the Z basis but becomes observable when a second Hadamard makes the two amplitudes interfere: H|+> = |0> (the two paths add constructively into |0>), and H|-> = |1> (they cancel in |0> and add in |1>). So X readout gives 0 with probability 1 for |+> and with probability 0 for |->, deterministically on an ideal simulator. On the Bloch sphere, |+> and |-> are the opposite ends (+X and -X) of an axis perpendicular to Z: they share the same Z projection (0) but have opposite X projection.

**Conclusion.** The Z gate flips the sign of the |1> amplitude (a rotation by pi about the Z axis, +X to -X). Measurement results in Z cannot reveal it, but the X measurement can. The simulated frequencies match the predictions: exact for deterministic cases and within sampling fluctuation for the 1/2 cases."""),
]

e2=[
(M,"""# Experiment 2: Multi-qubit computing
**Course:** Introduction to Quantum Computing (Semester III, DBATU)

Same ideal simulator, 1,024 shots. Classical bits map q0 -> c0 and q1 -> c1. Qiskit prints two-bit strings as `c1c0`, so the string `01` means q1=0, q0=1. XX readout: apply H on both qubits before measuring."""),
(C,"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from IPython.display import display
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, partial_trace, entropy
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator

SHOTS = 1024
backend = AerSimulator()
KEYS = ["00", "01", "10", "11"]

def product_prep(qc):
    qc.h(0)
def bell_prep(qc):
    qc.h(0); qc.cx(0, 1)
def make(prep, basis=None):
    qc = QuantumCircuit(2, 2 if basis else 0)
    prep(qc)
    if basis == "XX":
        qc.h(0); qc.h(1)
    if basis:
        qc.measure(0, 0); qc.measure(1, 1)     # q0 -> c0, q1 -> c1
    return qc

def run(qc, shots, seed):
    c = backend.run(transpile(qc, backend), shots=shots, seed_simulator=seed).result().get_counts()
    return Counter({k: c.get(k, 0) for k in KEYS})"""),
(M,"""## Step 1: Circuits and unmeasured statevectors"""),
(C,"""for title, prep in (("Product state: H on q0 only", product_prep), ("Bell state |Phi+>: H(q0), CNOT(q0->q1)", bell_prep)):
    qc = make(prep)
    fig = qc.draw("mpl"); fig.suptitle(title); display(fig); plt.close("all")
    sv = Statevector(qc)
    print(title)
    print("Statevector ordered |q1 q0> = |00>,|01>,|10>,|11>:", np.round(sv.data, 4))
    print(sv.draw("latex_source"), "\\n")"""),
(M,"""Product state: q0 in |+>, q1 in |0>, so |psi> = |0>_q1 (x) (|0>+|1>)/sqrt2_q0 = (|00> + |01>)/sqrt2 in `q1q0` ordering. Bell state: (|00> + |11>)/sqrt2."""),
(M,"""## Step 2: ZZ and XX measurements (fresh copies)"""),
(C,"""def stats(counts):
    n = sum(counts.values())
    p = {k: counts[k] / n for k in KEYS}
    # key = c1c0
    return {
        "n": n,
        "joint": p,
        "P(q0=1)": p["01"] + p["11"],
        "P(q1=1)": p["10"] + p["11"],
        "agreement": (counts["00"] + counts["11"]) / n,
    }

res = {}
res[("Product", "ZZ")] = run(make(product_prep, "ZZ"), SHOTS, 11)
res[("Product", "XX")] = run(make(product_prep, "XX"), SHOTS, 12)
res[("Bell",    "ZZ")] = run(make(bell_prep, "ZZ"), SHOTS, 13)
res[("Bell",    "XX")] = run(make(bell_prep, "XX"), SHOTS, 14)

# Step 3: incoherent mixture: |00> branch and |11> branch (X on both wires), 512 shots per basis each
def zero_prep(qc): pass
def eleven_prep(qc): qc.x(0); qc.x(1)
for basis, s in (("ZZ", 21), ("XX", 23)):
    a = run(make(zero_prep, basis), 512, s)
    b = run(make(eleven_prep, basis), 512, s + 1)
    res[("Mixture", basis)] = a + b            # pooled counts (1,024 total)
    res[("Mixture-branch|00>", basis)] = a
    res[("Mixture-branch|11>", basis)] = b"""),
(C,"""for basis in ("ZZ", "XX"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, prep in zip(axes, ("Product", "Bell", "Mixture")):
        plot_histogram(dict(res[(prep, basis)]), ax=ax, bar_labels=True)
        ax.set_title(f"{prep}: {basis} readout (1,024 shots)\\nlabels are c1c0")
        ax.set_xlabel("Outcome (c1c0)"); ax.set_ylabel("Counts"); ax.set_ylim(0, SHOTS*1.1)
    plt.tight_layout(); plt.show()"""),
(M,"""## Comparison table: joint probabilities, marginals and agreement rates"""),
(C,"""EXPECT = {  # expected agreement
    ("Product","ZZ"): 0.5, ("Product","XX"): 0.5,
    ("Bell","ZZ"): 1.0, ("Bell","XX"): 1.0,
    ("Mixture","ZZ"): 1.0, ("Mixture","XX"): 0.5,
}
rows = []
for (prep, basis) in EXPECT:
    s = stats(res[(prep, basis)])
    row = {"Preparation": prep, "Basis": basis, **{f"P({k})": round(s['joint'][k], 4) for k in KEYS},
           "P(q0=1)": round(s["P(q0=1)"], 4), "P(q1=1)": round(s["P(q1=1)"], 4),
           "Agreement (obs)": round(s["agreement"], 4), "Agreement (expected)": EXPECT[(prep, basis)],
           "Total shots": s["n"]}
    rows.append(row)
comparison = pd.DataFrame(rows)
display(comparison)
print("Raw counts (c1c0):")
for k, v in res.items():
    if "branch" not in k[0]: print(k, dict(v))"""),
(M,"""## Step 4: The Bell state cannot be factored
**Algebraic argument.** Suppose |Phi+> = (a|0> + b|1>) (x) (c|0> + d|1>) = ac|00> + ad|01> + bc|10> + bd|11>. Matching with (|00>+|11>)/sqrt2 needs ac = 1/sqrt2 and bd = 1/sqrt2 (both non-zero) but ad = 0 and bc = 0. If ad = 0 then a = 0 or d = 0, which makes ac = 0 or bd = 0, a contradiction. So no single-qubit states a,b,c,d exist: the Bell state is **entangled**. Equivalently, the amplitude matrix [[1,0],[0,1]]/sqrt2 has rank 2 (a product state has rank 1)."""),
(C,"""bell_sv = Statevector(make(bell_prep))
prod_sv = Statevector(make(product_prep))
M_bell = bell_sv.data.reshape(2, 2)      # M[q1, q0]
M_prod = prod_sv.data.reshape(2, 2)
print("Rank of amplitude matrix: Bell =", np.linalg.matrix_rank(M_bell), "| product =", np.linalg.matrix_rank(M_prod))
print("det(amplitude matrix): Bell =", np.round(np.linalg.det(M_bell), 4), "| product =", np.round(np.linalg.det(M_prod), 4))
for name, sv in (("Bell", bell_sv), ("Product", prod_sv)):
    rho0 = partial_trace(sv, [1])         # reduced state of q0
    print(f"{name}: purity of q0 = {rho0.purity().real:.3f}, entanglement entropy = {entropy(rho0, base=2):.3f} bits")
print("Reduced state of q0 in Bell state:\\n", np.round(partial_trace(bell_sv, [1]).data, 3))"""),
(M,"""**Numerical check.** The Bell state's amplitude matrix has rank 2 and non-zero determinant, and each qubit alone is maximally mixed (purity 0.5, 1 bit of entanglement entropy). The product state has rank 1, a pure local state (purity 1) and zero entropy.

**Interpretation of the two bases and why the mixture differs.**
* **ZZ:** Bell and the mixture (50% |00>, 50% |11>) both give 00 and 11 with probability 1/2 each, agreement 1, and uniform marginals. A ZZ measurement cannot distinguish a superposition (|00>+|11>)/sqrt2 from a classical coin flip between |00> and |11>, because the relative phase between |00> and |11> is invisible in the Z basis.
* **XX:** In the XX basis |Phi+> = (|++> + |-->)/sqrt2, so only outcomes 00 and 11 occur: perfectly correlated (agreement 1) while each qubit's marginal is still uniform (1/2). The mixture of |00> and |11> becomes, after H on both qubits, a uniform distribution over all four outcomes with probability 1/4 each (agreement about 1/2), because each of the branches |00> and |11> is a product of |+/-> states and carries no correlation in the X basis.
* The XX measurement makes the **phase** (coherence) between |00> and |11> observable through interference: for the Bell state the amplitudes for outcomes 01 and 10 cancel, but for the mixture there is nothing to cancel with. Correlation in **both** bases (not just one) with uniform local marginals is the signature of entanglement; classical randomness gives correlation only in the basis in which it was prepared.
* Product state: only q0 is random, so ZZ gives {00, 01} and XX gives {00, 10}, with agreement about 1/2 in both and no correlation between qubits."""),
]
json.dump(nb(e1),open("Experiment_1_Single_Qubit.ipynb","w"),indent=1)
json.dump(nb(e2),open("Experiment_2_Multi_Qubit.ipynb","w"),indent=1)

