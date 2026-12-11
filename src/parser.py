import json
from pathlib import Path
from typing import List, Tuple
import fitz  # PyMuPDF
from openai import OpenAI
from src.config import settings
from src.schema import STWDocumentExtraction

try:
    from docling.document_converter import DocumentConverter
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False


EXTRACTION_SYSTEM_PROMPT = """
You are a senior clinical informatician extracting structured knowledge from official
Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs) and clinical guidelines.

Rules:
1. Extract EVERY symptom, diagnostic test, drug, exact dosage regimen, red flag, referral criterion, and decision-tree step.
2. Preserve exact numeric dosages, units, frequencies (OD/BD/TDS), and thresholds (e.g., BP >= 140/90 mmHg).
3. Do NOT invent clinical facts not present in the source text.
4. Return valid JSON strictly matching the requested schema.
"""


class ICMRParser:
    def __init__(self):
        self.client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        self.converter = DocumentConverter() if DOCLING_AVAILABLE else None

    def pdf_to_markdown(self, pdf_path: Path) -> str:
        """Convert PDF to layout-aware Markdown using Docling, falling back to PyMuPDF."""
        if self.converter:
            try:
                result = self.converter.convert(str(pdf_path))
                return result.document.export_to_markdown()
            except Exception as e:
                print(f"[WARN] Docling failed on {pdf_path.name} ({e}); falling back to PyMuPDF.")

        doc = fitz.open(str(pdf_path))
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n\n---\n\n".join(pages)

    def chunk_text(self, text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
        """Split long guidelines into overlapping chunks for GuidelineChunk nodes."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + max_chars
            chunks.append(text[start:end].strip())
            start = end - overlap
        return [c for c in chunks if len(c) > 80]

    def extract_structured_stw(self, markdown_text: str, filename: str) -> STWDocumentExtraction:
        """Use LLM structured outputs to extract the clinical ontology from a guideline."""
        # Truncate single-call context safely if a full guideline is massive;
        # for multi-chapter full guidelines, call per section/chapter.
        prompt_text = markdown_text[:28000]

        completion = self.client.beta.chat.completions.parse(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Source file: {filename}\n\nExtract the complete ICMR clinical workflow:\n\n{prompt_text}",
                },
            ],
            response_format=STWDocumentExtraction,
            temperature=0.0,
        )
        return completion.choices[0].message.parsed

    def process_pdf(self, pdf_path: Path) -> Tuple[STWDocumentExtraction, List[str]]:
        markdown = self.pdf_to_markdown(pdf_path)
        extraction = self.extract_structured_stw(markdown, pdf_path.name)
        chunks = self.chunk_text(markdown)
        return extraction, chunks