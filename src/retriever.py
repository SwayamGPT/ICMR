from typing import List, Dict, Any
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from src.config import settings


class HybridClinicalRetriever:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )
        self.embedder = SentenceTransformer(settings.embedding_model)

    def close(self):
        self.driver.close()

    def retrieve(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        query_embedding = self.embedder.encode(query, normalize_embeddings=True).tolist()

        # 1. Vector search on Condition nodes + 2-hop clinical subgraph expansion
        subgraph_cypher = """
        CALL db.index.vector.queryNodes('condition_vector_idx', $top_k, $embedding)
        YIELD node AS c, score
        WHERE score >= 0.55
        MATCH (g:Guideline)-[:COVERS]->(c)-[:BELONGS_TO]->(sp:Specialty)
        OPTIONAL MATCH (c)-[:PRESENTS_WITH]->(s:Symptom)
        OPTIONAL MATCH (c)-[:DIAGNOSED_BY]->(d:DiagnosticTest)
        OPTIONAL MATCH (c)-[t:TREATED_WITH]->(m:Medication)-[:HAS_REGIMEN]->(dr:DosageRegimen)
        OPTIONAL MATCH (c)-[:HAS_RED_FLAG]->(rf:RedFlag)
        OPTIONAL MATCH (c)-[:REQUIRES_REFERRAL]->(rc:ReferralCriteria)
        OPTIONAL MATCH (c)-[:MANAGED_NON_PHARM]->(np:NonPharmIntervention)
        OPTIONAL MATCH (g)-[:HAS_STEP]->(cs:ClinicalStep)
        RETURN
            g.title AS guideline,
            g.edition_year AS year,
            sp.name AS specialty,
            c.name AS condition,
            score,
            collect(DISTINCT s.name) AS symptoms,
            collect(DISTINCT d.name) AS diagnostics,
            collect(DISTINCT {
                drug: m.name,
                line: t.line,
                dose: dr.dose,
                route: dr.route,
                frequency: dr.frequency,
                duration: dr.duration
            }) AS treatments,
            collect(DISTINCT np.description) AS non_pharmacological,
            collect(DISTINCT rf.description) AS red_flags,
            collect(DISTINCT rc.description) AS referral_criteria,
            collect(DISTINCT {
                step_id: cs.step_id,
                care_level: cs.care_level,
                action: cs.action
            }) AS clinical_steps
        ORDER BY score DESC
        """

        # 2. Vector search on GuidelineChunk nodes for granular prose/table details
        chunk_cypher = """
        CALL db.index.vector.queryNodes('chunk_vector_idx', 5, $embedding)
        YIELD node AS ch, score
        WHERE score >= 0.55
        MATCH (g:Guideline)-[:HAS_CHUNK]->(ch)
        RETURN g.title AS guideline, g.edition_year AS year, ch.text AS text, score
        ORDER BY score DESC
        """

        with self.driver.session() as session:
            subgraphs = session.run(
                subgraph_cypher, embedding=query_embedding, top_k=top_k
            ).data()
            chunks = session.run(chunk_cypher, embedding=query_embedding).data()

        return {
            "matched_subgraphs": subgraphs,
            "supporting_chunks": chunks,
        }