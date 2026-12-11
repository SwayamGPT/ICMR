from typing import List, Optional
from pydantic import BaseModel, Field


class DosageRegimen(BaseModel):
    drug_name: str = Field(..., description="Generic drug name (e.g., Metformin)")
    dose: str = Field(..., description="Exact dose (e.g., 500 mg)")
    route: str = Field(default="Oral", description="Route of administration")
    frequency: str = Field(..., description="Frequency (e.g., BD, OD, TDS)")
    duration: str = Field(default="As directed", description="Duration of therapy")
    line_of_therapy: str = Field(
        default="First-line",
        description="First-line, Second-line, Adjunctive, or Emergency"
    )
    contraindications: List[str] = Field(default_factory=list)


class ClinicalStep(BaseModel):
    step_id: str = Field(..., description="Unique step identifier within the STW, e.g., S1")
    care_level: str = Field(default="Primary", description="Primary, Secondary, or Tertiary")
    action: str = Field(..., description="Clinical action or decision at this step")
    next_step_id: Optional[str] = Field(default=None, description="Next step_id if applicable")
    branch_condition: Optional[str] = Field(
        default=None, description="Condition triggering transition, e.g., 'If SpO2 < 94%'"
    )


class STWDocumentExtraction(BaseModel):
    guideline_title: str = Field(..., description="Official ICMR STW or Guideline title")
    specialty: str = Field(..., description="Clinical specialty (e.g., Cardiology, Pediatrics)")
    edition_year: int = Field(default=2022, description="Publication or edition year")
    condition: str = Field(..., description="Primary disease or clinical condition")
    aliases: List[str] = Field(default_factory=list, description="Synonyms or ICD-10 terms")
    symptoms: List[str] = Field(default_factory=list)
    diagnostic_tests: List[str] = Field(default_factory=list)
    differential_diagnoses: List[str] = Field(default_factory=list)
    treatments: List[DosageRegimen] = Field(default_factory=list)
    non_pharmacological: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    referral_criteria: List[str] = Field(default_factory=list)
    clinical_steps: List[ClinicalStep] = Field(default_factory=list)