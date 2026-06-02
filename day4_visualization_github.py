"""Visualize a QAOA-based Max-Cut solution on a random graph.

This script:
1. Builds an Erdos-Renyi random graph.
2. Formulates the graph's Max-Cut problem as a QUBO.
3. Solves the QUBO with QAOA using Qiskit.
4. Plots both the sampled bitstring distribution and the final graph coloring.
5. Computes the exact optimal cut by brute force for comparison.
"""

import sys
import warnings
from itertools import product

import matplotlib.pyplot as plt
import networkx as nx
from qiskit import Aer
from qiskit.algorithms import QAOA
from qiskit.algorithms.optimizers import COBYLA
from qiskit.utils import QuantumInstance
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

# Create a reproducible Erdos-Renyi graph G(n, p).
n = 8
p = 0.5
seed = 42
G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
nodes_list = sorted(G.nodes())

# Build a Max-Cut QUBO where x_i in {0, 1} indicates which side of the cut
# each node belongs to.
qp = QuadraticProgram()
for node in nodes_list:
    qp.binary_var(name=f"x{node}")

linear = {f"x{node}": 0 for node in nodes_list}
for i, j in G.edges():
    linear[f"x{i}"] = linear.get(f"x{i}", 0) + 1
    linear[f"x{j}"] = linear.get(f"x{j}", 0) + 1

quadratic = {}
for i, j in G.edges():
    quadratic[(f"x{i}", f"x{j}")] = -2

qp.maximize(quadratic=quadratic, linear=linear)

# Run QAOA on the simulator to approximate the Max-Cut solution.
backend = Aer.get_backend("qasm_simulator")
shots = 1024
quantum_instance = QuantumInstance(backend=backend, shots=shots)
optimizer = COBYLA(maxiter=200)
qaoa = QAOA(optimizer=optimizer, reps=2, quantum_instance=quantum_instance)
meo = MinimumEigenOptimizer(qaoa)

result = meo.solve(qp)
bitstring = [int(result.x[i]) for i in range(len(nodes_list))]

print("QAOA solution bitstring:", bitstring)
cut_size = sum(
    1 for (u, v) in G.edges() if bitstring[nodes_list.index(u)] != bitstring[nodes_list.index(v)]
)
print("Cut size:", cut_size)

# If sample data is available, plot the measured probability of each returned bitstring.
samples = getattr(result, "samples", None)
if samples:
    sample_probs = []
    for sample in samples:
        bit_label = "".join(str(int(int(x))) for x in sample.x)
        probability = getattr(sample, "probability", None)
        if probability is None:
            probability = getattr(sample, "prob", 0)
        count = int(round(float(probability) * shots))
        sample_probs.append((bit_label, float(probability), count))

    sample_probs.sort(key=lambda item: item[1], reverse=True)

    labels = [item[0] for item in sample_probs]
    probs = [item[1] for item in sample_probs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    bars = ax.bar(range(len(labels)), probs, color="tab:blue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60)
    ax.set_xlabel("Bitstring")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.0)
    ax.set_title("QAOA sample distribution")
    for bar, probability in zip(bars, probs):
        height = bar.get_height()
        ax.annotate(
            f"{probability:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    graph_ax = axes[1]

# Color nodes by partition assignment and highlight cut edges in green.
node_colors = [
    "lightcoral" if bitstring[nodes_list.index(node)] == 1 else "lightblue"
    for node in nodes_list
]

edge_colors = []
for u, v in G.edges():
    iu = nodes_list.index(u)
    iv = nodes_list.index(v)
    edge_colors.append("green" if bitstring[iu] != bitstring[iv] else "gray")

if "graph_ax" not in locals():
    fig, graph_ax = plt.subplots(1, 1, figsize=(8, 8))

pos = nx.spring_layout(G, seed=seed)
nx.draw_networkx_nodes(
    G, pos, nodelist=nodes_list, node_color=node_colors, node_size=1000, ax=graph_ax
)
nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=2, ax=graph_ax)
nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold", ax=graph_ax)
graph_ax.set_title(f"Max-Cut partition: {bitstring}")
graph_ax.axis("off")

plt.tight_layout()
try:
    fig.savefig("solution_and_histogram.png", dpi=200)
except Exception:
    plt.savefig("solution_and_histogram.png", dpi=200)

plt.show()
try:
    plt.close(fig)
except Exception:
    plt.close("all")

# Compute the exact optimum by checking every possible partition.
edges = list(G.edges())
best_cut, best_bits = -1, None
for bits in product([0, 1], repeat=G.number_of_nodes()):
    cut = sum(1 for u, v in edges if bits[u] != bits[v])
    if cut > best_cut:
        best_cut, best_bits = cut, bits

print("Max cut size:", best_cut)
print("Optimal partition:", best_bits)
