"""Visualize P3 graph in Mermaid format."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from pipelines.p3_agent_oriented.graph import build_p3_graph

graph = build_p3_graph(
    retriever=None,
    match_chain=None,
    entity_extraction_chain=None,
    cell_extraction_chain=None,
    query_gen_chain=None,
    top_k_context=5,
    query_config=None,
)

mermaid = graph.get_graph().draw_mermaid()
print(mermaid)

Path("p3_graph.mmd").write_text(mermaid)

# Optional: render to PNG (needs internet — calls mermaid.ink)
try:
    graph.get_graph().draw_mermaid_png(output_file_path="p3_graph.png")
except Exception as e:
    print(f"PNG render skipped: {e}")