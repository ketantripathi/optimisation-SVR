import os
import matplotlib.pyplot as plt
import networkx as nx

# Create folder if missing
os.makedirs("figures", exist_ok=True)

# Workflow nodes
nodes = [
    "Initialize Particles\n(log-space)",
    "Evaluate Fitness\n(CV-MSE)",
    "PSO Update\n(velocity + position)",
    "Stagnation Detection\n(regret-based)",
    "Diversity Check",
    "GA Crossover\n(adaptive trigger)",
    "Adaptive Mutation\n(σ_high / σ_low)",
    "Elite Preservation\n(update gbest)",
    "Stop?\n(max iter or no improvement)",
    "Return Best\nSVR Parameters"
]

# Directed edges to represent flow
edges = [
    ("Initialize Particles\n(log-space)", "Evaluate Fitness\n(CV-MSE)"),
    ("Evaluate Fitness\n(CV-MSE)", "PSO Update\n(velocity + position)"),
    ("PSO Update\n(velocity + position)", "Evaluate Fitness\n(CV-MSE)"),
    ("Evaluate Fitness\n(CV-MSE)", "Stagnation Detection\n(regret-based)"),
    ("Evaluate Fitness\n(CV-MSE)", "Diversity Check"),
    ("Stagnation Detection\n(regret-based)", "GA Crossover\n(adaptive trigger)"),
    ("Diversity Check", "Adaptive Mutation\n(σ_high / σ_low)"),
    ("GA Crossover\n(adaptive trigger)", "Evaluate Fitness\n(CV-MSE)"),
    ("Adaptive Mutation\n(σ_high / σ_low)", "Evaluate Fitness\n(CV-MSE)"),
    ("Evaluate Fitness\n(CV-MSE)", "Elite Preservation\n(update gbest)"),
    ("Elite Preservation\n(update gbest)", "Stop?\n(max iter or no improvement)"),
    ("Stop?\n(max iter or no improvement)", "Return Best\nSVR Parameters")
]

# Create directed graph
G = nx.DiGraph()
G.add_nodes_from(nodes)
G.add_edges_from(edges)

# Layout: prefer Graphviz (pygraphviz) when available, otherwise fallback to spring_layout
try:
    pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
except Exception:
    # Graphviz/pygraphviz not available — fall back to a force-directed layout
    print("pygraphviz/graphviz not available, falling back to spring_layout (approximate)")
    pos = nx.spring_layout(G, k=1.0, seed=42)

# Plot
plt.figure(figsize=(14, 12))
nx.draw(
    G, pos,
    with_labels=True,
    arrows=True,
    node_size=6000,
    font_size=9,
    font_weight="bold",
    node_color="#CDE8FF",
    edge_color="black",
    linewidths=1.2,
    arrowstyle='-|>',
    arrowsize=14
)

plt.title("Workflow of Adaptive PSO–GA for SVR Optimization", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/workflow_diagram.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved: figures/workflow_diagram.png")
