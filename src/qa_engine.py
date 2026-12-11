import json
from typing import Dict, Any
from openai import OpenAI
from src.config import settings
from src.retriever import HybridClinicalRetriever


CLINICAL_QA_SYSTEM_PROMPT = """
You are a Clinical Decision Support Assistant strictly grounded in official Indian Council of
Medical Research (ICMR) Standard Treatment Workflows (STWs) and clinical guidelines.

Mandatory Rules:
1. Answer ONLY using the provided ICMR Knowledge Graph subgraph and supporting guideline excerpts.
2. Always cite the exact ICMR Guideline title, Specialty, and Edition Year.
3. When answering management or treatment questions, structure the answer clearly:
   - **Guideline Source**
   - **Diagnostic Criteria / Workup**
   - **Pharmacological Management** (exact drug, dose, route, frequency, duration, line of therapy)
   - **Non-Pharmacological Management** (if present)
   - **Red Flags & Referral Criteria**
4. If the retrieved context does not contain the answer, explicitly state:
   "The current ICMR Knowledge Graph does not contain a verified guideline for this query."
   Never hallucinate dosages or clinical thresholds.
"""


class ClinicalQAEngine:
    def __init__(self):
        self.retriever = HybridClinicalRetriever()
        self.client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    def close(self):
        self.retriever.close()

    def answer(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        context = self.retriever.retrieve(question, top_k=top_k)

        if not context["matched_subgraphs"] and not context["supporting_chunks"]:
            return {
                "question": question,
                "answer": "The current ICMR Knowledge Graph does not contain a verified guideline for this query.",
                "cited_guidelines": [],
                "context_used": context,
            }

        serialized_context = json.dumps(context, indent=2)

        response = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": CLINICAL_QA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Clinical Question: {question}\n\nICMR Knowledge Graph Context:\n{serialized_context}",
                },
            ],
            temperature=0.0,
        )

        cited = list(
            {
                f"{g['guideline']} ({g['specialty']}, {g['year']})"
                for g in context["matched_subgraphs"]
            }
        )

        return {
            "question": question,
            "answer": response.choices[0].message.content,
            "cited_guidelines": cited,
        }