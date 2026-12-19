import json
import networkx as nx
import matplotlib.pyplot as plt

from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:0.6b", temperature=0, reasoning=False)

document = """
David works at Infosys.
Infosys is located in Bangalore.
David manages an AI Project.
Sara works on the AI Project.
Sara lives in Mumbai.
Infosys develops AI Solutions.
"""

graph = nx.MultiDiGraph()

# Extract relationships automatically

for sentence in document.strip().splitlines():

    if not sentence.strip():
        continue

    prompt = f"""
    Extract all relationships from the sentence.

    Remove articles such as a, an and the from entity names.
    Do not invent information.

    Example:
    John works at Google.

    Output:
    {{
        "triples": [
            ["John", "works_at", "Google"]
        ]
    }}

    Sentence:
    {sentence}
    """

    response = llm.bind(format="json").invoke(prompt)

    triples = json.loads(response.content)["triples"]

    for subject, relation, obj in triples:

        graph.add_edge(subject, obj, relation=relation)

# Display relationships

for subject, obj, data in graph.edges(data=True):
    print(subject, data["relation"], obj)

# Visualize graph

pos = nx.spring_layout(graph, seed=42)

nx.draw(graph, pos, with_labels=True,
        node_size=2500, node_color="lightblue")

labels = nx.get_edge_attributes(graph, "relation")

nx.draw_networkx_edge_labels(graph, pos, edge_labels=labels)

plt.show()