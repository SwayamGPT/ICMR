from src.graph_builder import ICMRGraphBuilder
from src.qa_engine import ClinicalQAEngine

TEST_QUERIES = [
    "What is the first-line pharmacological management and referral criteria for Type 2 Diabetes Mellitus according to ICMR?",
    "What are the red flag signs and emergency management for pediatric community-acquired pneumonia?",
    "How should acute coronary syndrome be managed at a primary care level before referral?",
]


def main():
    builder = ICMRGraphBuilder()
    stats = builder.get_graph_stats()
    print("=== Graph Verification ===")
    print(f"Total Nodes: {stats['total_nodes']} (Requirement >14,000: {stats['meets_14k_requirement']})")
    for row in stats["nodes_by_label"]:
        print(f"  - {row['label']}: {row['count']}")
    builder.close()

    engine = ClinicalQAEngine()
    print("\n=== Clinical Q&A Spot Check ===")
    for q in TEST_QUERIES:
        res = engine.answer(q)
        print(f"\nQ: {q}")
        print(f"Cited Guidelines: {res['cited_guidelines']}")
        print(f"Answer Preview: {res['answer'][:400]}...")
    engine.close()


if __name__ == "__main__":
    main()