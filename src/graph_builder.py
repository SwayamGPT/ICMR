import hashlib
from typing import List, Dict, Any
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from src.config import settings
from src.schema import STWDocumentExtraction


class ICMRGraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )
        self.embedder = SentenceTransformer(settings.embedding_model)

    def close(self):
        self.driver.close()

    def setup_schema(self):
        """Create uniqueness constraints, vector indexes, and full-text indexes."""
        statements = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Specialty) REQUIRE s.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (g:Guideline) REQUIRE g.title IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Medication) REQUIRE m.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (sym:Symptom) REQUIRE sym.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:DiagnosticTest) REQUIRE d.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ch:GuidelineChunk) REQUIRE ch.chunk_id IS UNIQUE",
            # Vector index on Condition nodes
            f"""
            CREATE VECTOR INDEX condition_vector_idx IF NOT EXISTS
            FOR (c:Condition) ON (c.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {settings.embedding_dim},
                `vector.similarity_function`: 'cosine'
            }}}}
            """,
            # Vector index on GuidelineChunk nodes for fine-grained recall
            f"""
            CREATE VECTOR INDEX chunk_vector_idx IF NOT EXISTS
            FOR (ch:GuidelineChunk) ON (ch.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {settings.embedding_dim},
                `vector.similarity_function`: 'cosine'
            }}}}
            """,
            # Full-text index for exact clinical term / drug / condition matching
            """
            CREATE FULLTEXT INDEX clinical_fulltext_idx IF NOT EXISTS
            FOR (n:Condition|Guideline|Medication|Symptom)
            ON EACH [n.name, n.title, n.aliases_text]
            """,
        ]
        with self.driver.session() as session:
            for stmt in statements:
                session.run(stmt)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self.embedder.encode(texts, normalize_embeddings=True).tolist()

    def build_record_payload(
        self, ext: STWDocumentExtraction, chunks: List[str], source_file: str
    ) -> Dict[str, Any]:
        """Prepare a single STW + chunks with embeddings for Cypher UNWIND ingestion."""
        condition_text = (
            f"{ext.condition}. Specialty: {ext.specialty}. "
            f"Aliases: {', '.join(ext.aliases)}. "
            f"Symptoms: {', '.join(ext.symptoms[:10])}."
        )
        all_texts = [condition_text] + chunks
        embeddings = self._embed(all_texts)

        cond_embedding = embeddings[0]
        chunk_embeddings = embeddings[1:]

        chunk_payload = []
        for idx, (text, emb) in enumerate(zip(chunks, chunk_embeddings)):
            chunk_id = hashlib.md5(f"{source_file}_{idx}".encode()).hexdigest()
            chunk_payload.append({
                "chunk_id": chunk_id,
                "index": idx,
                "text": text,
                "embedding": emb,
            })

        return {
            "source_file": source_file,
            "guideline_title": ext.guideline_title.strip(),
            "specialty": ext.specialty.strip(),
            "edition_year": ext.edition_year,
            "condition": ext.condition.strip(),
            "aliases_text": " | ".join(ext.aliases),
            "condition_embedding": cond_embedding,
            "symptoms": [s.strip() for s in ext.symptoms if s.strip()],
            "diagnostic_tests": [d.strip() for d in ext.diagnostic_tests if d.strip()],
            "differentials": [df.strip() for df in ext.differential_diagnoses if df.strip()],
            "non_pharma": [np.strip() for np in ext.non_pharmacological if np.strip()],
            "red_flags": [rf.strip() for rf in ext.red_flags if rf.strip()],
            "referral_criteria": [rc.strip() for rc in ext.referral_criteria if rc.strip()],
            "treatments": [t.model_dump() for t in ext.treatments],
            "clinical_steps": [s.model_dump() for s in ext.clinical_steps],
            "chunks": chunk_payload,
        }

    def ingest_batch(self, records: List[Dict[str, Any]]):
        """Batch-inject structured clinical nodes, decision steps, and chunks."""
        cypher = """
        UNWIND $records AS row

        MERGE (sp:Specialty {name: row.specialty})
        MERGE (g:Guideline {title: row.guideline_title})
          SET g.edition_year = row.edition_year,
              g.source_file = row.source_file
        MERGE (c:Condition {name: row.condition})
          SET c.aliases_text = row.aliases_text,
              c.embedding = row.condition_embedding

        MERGE (g)-[:COVERS]->(c)
        MERGE (c)-[:BELONGS_TO]->(sp)

        FOREACH (sym IN row.symptoms |
            MERGE (s:Symptom {name: sym})
            MERGE (c)-[:PRESENTS_WITH]->(s)
        )

        FOREACH (test IN row.diagnostic_tests |
            MERGE (d:DiagnosticTest {name: test})
            MERGE (c)-[:DIAGNOSED_BY]->(d)
        )

        FOREACH (diff IN row.differentials |
            MERGE (df:DifferentialDiagnosis {name: diff})
            MERGE (c)-[:DIFFERENTIAL_OF]->(df)
        )

        FOREACH (np IN row.non_pharma |
            CREATE (npt:NonPharmIntervention {description: np})
            MERGE (c)-[:MANAGED_NON_PHARM]->(npt)
        )

        FOREACH (rf IN row.red_flags |
            CREATE (r:RedFlag {description: rf})
            MERGE (c)-[:HAS_RED_FLAG]->(r)
        )

        FOREACH (ref IN row.referral_criteria |
            CREATE (rc:ReferralCriteria {description: ref})
            MERGE (c)-[:REQUIRES_REFERRAL]->(rc)
        )

        FOREACH (tx IN row.treatments |
            MERGE (m:Medication {name: tx.drug_name})
            CREATE (dr:DosageRegimen {
                dose: tx.dose,
                route: tx.route,
                frequency: tx.frequency,
                duration: tx.duration
            })
            MERGE (c)-[:TREATED_WITH {line: tx.line_of_therapy}]->(m)
            MERGE (m)-[:HAS_REGIMEN]->(dr)
            FOREACH (contra IN tx.contraindications |
                MERGE (ct:Contraindication {description: contra})
                MERGE (m)-[:CONTRAINDICATED_IN]->(ct)
            )
        )

        FOREACH (st IN row.clinical_steps |
            MERGE (cs:ClinicalStep {uid: row.guideline_title + '_' + st.step_id})
              SET cs.step_id = st.step_id,
                  cs.care_level = st.care_level,
                  cs.action = st.action
            MERGE (g)-[:HAS_STEP]->(cs)
        )

        FOREACH (ch IN row.chunks |
            MERGE (chunk:GuidelineChunk {chunk_id: ch.chunk_id})
              SET chunk.index = ch.index,
                  chunk.text = ch.text,
                  chunk.embedding = ch.embedding
            MERGE (g)-[:HAS_CHUNK]->(chunk)
        )
        """
        step_links_cypher = """
        UNWIND $records AS row
        UNWIND row.clinical_steps AS st
        WITH row, st WHERE st.next_step_id IS NOT NULL
        MATCH (s1:ClinicalStep {uid: row.guideline_title + '_' + st.step_id})
        MATCH (s2:ClinicalStep {uid: row.guideline_title + '_' + st.next_step_id})
        MERGE (s1)-[r:NEXT_STEP]->(s2)
          SET r.condition = coalesce(st.branch_condition, 'Proceed')
        """
        with self.driver.session() as session:
            session.run(cypher, records=records)
            session.run(step_links_cypher, records=records)

    def get_graph_stats(self) -> Dict[str, Any]:
        with self.driver.session() as session:
            total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            by_label = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC"
            ).data()
        return {
            "total_nodes": total_nodes,
            "total_relationships": total_rels,
            "meets_14k_requirement": total_nodes > 14000,
            "nodes_by_label": by_label,
        }