import networkx as nx
import matplotlib.pyplot as plt

graph = nx.DiGraph()

# Add entities and relationships

graph.add_edge("David", "Infosys", relation="works_at")
graph.add_edge("Infosys", "Bangalore", relation="located_in")
graph.add_edge("David", "AI Project", relation="manages")
graph.add_edge("Sara", "AI Project", relation="works_on")
graph.add_edge("Sara", "Mumbai", relation="lives_in")

# Display relationships

for subject, obj, data in graph.edges(data=True):
    print(subject, data["relation"], obj)

# Visualization

pos = nx.spring_layout(graph, seed=42)

nx.draw(
    graph,
    pos,
    with_labels=True,
    node_size=2500,
    node_color="lightblue"
)

labels = nx.get_edge_attributes(graph, "relation")

nx.draw_networkx_edge_labels(
    graph,
    pos,
    edge_labels=labels
)

plt.show()