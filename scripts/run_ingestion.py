from pathlib import Path
from tqdm import tqdm
from src.config import settings
from src.parser import ICMRParser
from src.graph_builder import ICMRGraphBuilder


def main():
    pdf_dir = Path(settings.pdf_dir)
    pdf_files = sorted(pdf_dir.glob("**/*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {pdf_dir.resolve()}. Place ICMR STW PDFs there and re-run.")
        return

    parser = ICMRParser()
    builder = ICMRGraphBuilder()
    builder.setup_schema()

    batch = []
    batch_size = 5

    for pdf_path in tqdm(pdf_files, desc="Ingesting ICMR Guidelines"):
        try:
            extraction, chunks = parser.process_pdf(pdf_path)
            payload = builder.build_record_payload(extraction, chunks, pdf_path.name)
            batch.append(payload)

            if len(batch) >= batch_size:
                builder.ingest_batch(batch)
                batch.clear()
        except Exception as e:
            print(f"[ERROR] Failed on {pdf_path.name}: {e}")

    if batch:
        builder.ingest_batch(batch)

    stats = builder.get_graph_stats()
    print("\n=== Ingestion Complete ===")
    print(f"Total Nodes:         {stats['total_nodes']}")
    print(f"Total Relationships: {stats['total_relationships']}")
    print(f"Meets >14,000 Nodes: {stats['meets_14k_requirement']}")
    builder.close()


if __name__ == "__main__":
    main()