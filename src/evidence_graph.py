import json
import re
from pathlib import Path

BASE = Path.home() / "Vaidh_Project" / "Applied_AI_Student_Pack" / "data"

CORPUS_FILE = BASE / "clean_corpus" / "documents.jsonl"
REFERENCE_FILE = BASE / "evaluation" / "retrieval_reference_passages.jsonl"

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)

SELECTED_QUERIES = ["Q01", "Q04", "Q10"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_label(text):
    return re.sub(r"[\r\n\"`]", " ", str(text)).strip()


def main():

    documents = {
        d["document_id"]: d
        for d in load_jsonl(CORPUS_FILE)
    }

    references = {
        r["query_id"]: r
        for r in load_jsonl(REFERENCE_FILE)
    }

    nodes = []
    edges = []

    added_nodes = set()
    added_edges = set()

    def add_node(node_id, node_type, label, **extra):
        if node_id not in added_nodes:
            nodes.append({
                "id": node_id,
                "type": node_type,
                "label": label,
                **extra
            })
            added_nodes.add(node_id)

    def add_edge(source, target, relationship):
        key = (source, target, relationship)

        if key not in added_edges:
            edges.append({
                "source": source,
                "target": target,
                "relationship": relationship
            })
            added_edges.add(key)

    for qid in SELECTED_QUERIES:

        if qid not in references:
            print("WARNING: Missing reference:", qid)
            continue

        reference = references[qid]

        query_id = "query_" + qid

        add_node(
            query_id,
            "query",
            qid + " - Search question"
        )

        for index, passage in enumerate(
            reference["relevant_passages"], start=1
        ):

            doc_id = passage["document_id"]

            if doc_id not in documents:
                print("WARNING: Missing document:", doc_id)
                continue

            doc = documents[doc_id]

            passage_id = f"passage_{qid}_{index}"
            document_node = "document_" + doc_id

            family_id = doc.get("case_family_id")

            add_node(
                passage_id,
                "passage",
                f"{qid} relevant passage {index}",
                exact_text=passage["exact_text"],
                offset_start=passage["offset_start"],
                offset_end=passage["offset_end"],
                offset_unit=passage["offset_unit"]
            )

            add_node(
                document_node,
                "judgment",
                doc.get("title", doc_id),
                document_id=doc_id,
                court=doc.get("court"),
                decision_date=doc.get("decision_date"),
                document_type=doc.get("document_type")
            )

            add_edge(query_id, passage_id, "has_relevant_evidence")
            add_edge(passage_id, document_node, "found_in")

            if family_id:
                family_node = "family_" + family_id

                add_node(
                    family_node,
                    "case_family",
                    "Case family: " + family_id
                )

                add_edge(
                    document_node,
                    family_node,
                    "belongs_to_case_family"
                )

            citations = doc.get("citations", [])

            if isinstance(citations, str):
                citations = [
                    item.strip()
                    for item in citations.split(",")
                    if item.strip()
                ]

            # Keep a maximum of three reported citation identifiers.
            for citation_index, citation in enumerate(
                citations[:3], start=1
            ):

                citation_node = (
                    f"citation_{doc_id}_{citation_index}"
                )

                add_node(
                    citation_node,
                    "reported_citation",
                    citation
                )

                add_edge(
                    document_node,
                    citation_node,
                    "has_reported_citation"
                )

    graph = {
        "description": (
            "Evidence graph for Q01, Q04 and Q10. "
            "Edges represent retrieved evidence and supplied metadata."
        ),
        "nodes": nodes,
        "edges": edges
    }

    # Save structured graph.
    json_path = OUTPUT_DIR / "evidence_graph.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)

    # Create Mermaid graph.
    mermaid_path = OUTPUT_DIR / "evidence_graph.mmd"

    with open(mermaid_path, "w", encoding="utf-8") as f:
        f.write("flowchart TD\n")

        for node in nodes:
            label = clean_label(node["label"])
            f.write(f'    {node["id"]}["{label}"]\n')

        for edge in edges:
            source = edge["source"]
            target = edge["target"]
            relationship = edge["relationship"]

            f.write(
                f'    {source} -->|{relationship}| {target}\n'
            )

    # Create Graphviz DOT graph.
    dot_path = OUTPUT_DIR / "evidence_graph.dot"

    with open(dot_path, "w", encoding="utf-8") as f:
        f.write("digraph EvidenceGraph {\n")
        f.write('    rankdir="LR";\n')
        f.write('    node [shape=box, style="rounded"];\n')

        for node in nodes:
            label = clean_label(node["label"])
            label = label.replace("\\", "\\\\").replace('"', '\\"')

            f.write(
                f'    "{node["id"]}" [label="{label}"];\n'
            )

        for edge in edges:
            f.write(
                f'    "{edge["source"]}" -> "{edge["target"]}" '
                f'[label="{edge["relationship"]}"];\n'
            )

        f.write("}\n")

    print("=" * 55)
    print("TASK 2 - EVIDENCE GRAPH")
    print("=" * 55)

    print("Queries:", SELECTED_QUERIES)
    print("Graph nodes:", len(nodes))
    print("Graph edges:", len(edges))

    print("\nFiles created:")
    print(json_path)
    print(mermaid_path)
    print(dot_path)

    print("\nEvidence paths:")

    for qid in SELECTED_QUERIES:
        print("\n", qid)

        for edge in edges:
            if edge["source"] == "query_" + qid:
                passage_id = edge["target"]

                for next_edge in edges:
                    if next_edge["source"] == passage_id:
                        doc_node = next_edge["target"]

                        doc = next(
                            n for n in nodes
                            if n["id"] == doc_node
                        )

                        print("  ->", doc["label"])

    print("\nEvidence graph created successfully.")


if __name__ == "__main__":
    main()
