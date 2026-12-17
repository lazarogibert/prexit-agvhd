import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from src.agent import ClinicalDecisionAgent
from src.counterfactuals import find_conformal_donor_counterfactuals
from src.inference import ConformalAGvHDPredictor

state = {}

FALLBACK_CASES = [
    {
        "case_id": "BMTCH-TEST-01",
        "recipient_age": 9.6, "recipient_gender": "male", "recipient_ABO": "A",
        "recipient_rh": "plus", "recipient_CMV": "present", "recipient_body_mass": 35.0,
        "disease": "Leukemia", "disease_group": "malignant", "donor_ABO": "A",
        "donor_age_below_35": "no", "donor_CMV": "present",
        "stem_cell_source": "peripheral_blood", "HLA_match": 0.9,
        "HLA_mismatch": "mismatched", "CD34_x1e6_per_kg": 7.2,
        "ground_truth_agvhd": 1,
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts_dir = Path("artifacts")
    cases_file = artifacts_dir / "test_cases.json"
    if cases_file.exists():
        with open(cases_file, "r", encoding="utf-8") as f:
            state["test_cases"] = json.load(f)
    else:
        state["test_cases"] = FALLBACK_CASES

    state["predictor"] = ConformalAGvHDPredictor(
        artifacts_dir=artifacts_dir,
        background_records=state["test_cases"],
    )
    state["agent"] = ClinicalDecisionAgent(predictor=state["predictor"])
    yield
    state.clear()


app = FastAPI(
    title="PREXIT-aGvHD API",
    description=(
        "Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD: "
        "Acute GvHD risk prediction with Monotonic Transfer Learning, Asymmetric Conformal Prediction, "
        "Counterfactual Donor Selection, Empirical Support Auditing, and Clinical Decision Agent."
    ),
    version="1.6.0",
    lifespan=lifespan,
)


class PatientDonorInput(BaseModel):
    case_id: Optional[str] = Field(default=None)
    ground_truth_agvhd: Optional[int] = Field(default=None)
    lang: Literal["es", "en"] = Field(default="es")

    # 8 immutable recipient features
    recipient_age: float = Field(..., ge=0.0, le=25.0)
    recipient_gender: Literal["male", "female"]
    recipient_ABO: Literal["0", "A", "B", "AB"]
    recipient_rh: Literal["plus", "minus"]
    recipient_CMV: Literal["present", "absent"]
    recipient_body_mass: float = Field(..., gt=2.0, le=150.0)
    disease: Literal["Leukemia", "chronic", "lymphoma", "nonmalignant"]
    disease_group: Literal["malignant", "nonmalignant"]

    # 7 actionable donor / graft features
    donor_ABO: Literal["0", "A", "B", "AB"]
    donor_age_below_35: Literal["yes", "no"]
    donor_CMV: Literal["present", "absent"]
    stem_cell_source: Literal["peripheral_blood", "bone_marrow"]
    HLA_match: Literal[1.0, 0.9, 0.8, 0.7]
    HLA_mismatch: Literal["matched", "mismatched"]
    CD34_x1e6_per_kg: float = Field(..., gt=0.1, le=100.0)

    alpha: Optional[Literal[0.05, 0.1, 0.2]] = Field(default=None)


class AgentConsultRequest(BaseModel):
    patient: PatientDonorInput
    message: str = Field(default="")
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    mode: Literal["chat", "gray_zone_adjudication"] = Field(default="chat")
    provider: Literal[
        "gemma",
        "gemma_31b",
        "gemma_hf",
        "local_onprem",
        "groq",
        "gemini",
        "huggingface",
    ] = Field(default="gemma")
    api_key: Optional[str] = Field(default=None)
    model_name: Optional[str] = Field(default=None)
    lang: Optional[Literal["es", "en"]] = Field(default=None)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "predictor" in state,
        "test_cases_available": len(state.get("test_cases", [])),
        "historical_cohort_size": len(state["predictor"].labeled_cohort) if "predictor" in state else 0,
    }


@app.get("/test-cases")
def get_test_cases():
    return {"cases": state.get("test_cases", [])}


@app.post("/predict")
def predict_risk(payload: PatientDonorInput):
    try:
        data = payload.model_dump(exclude={"alpha", "case_id", "ground_truth_agvhd", "lang"})
        pred = state["predictor"].predict_batch(pd.DataFrame([data]), alpha=payload.alpha)[0]
        pred["shap_explanation"] = state["predictor"].explain_patient_shap(data, lang=payload.lang)
        return pred
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend-donor")
def recommend_donor(payload: PatientDonorInput, top_k: int = 5):
    try:
        data = payload.model_dump(exclude={"alpha", "case_id", "ground_truth_agvhd", "lang"})
        res = find_conformal_donor_counterfactuals(
            patient_record=data,
            predictor=state["predictor"],
            alpha=payload.alpha,
            top_k=top_k,
            lang=payload.lang,
        )
        res["shap_explanation"] = state["predictor"].explain_patient_shap(data, lang=payload.lang)
        res["case_id"] = payload.case_id
        res["ground_truth_agvhd"] = payload.ground_truth_agvhd
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/similar-patients")
def get_similar_patients(
    payload: PatientDonorInput,
    min_similarity: float = Query(default=0.75, ge=0.50, le=0.99),
    selected_features: Optional[list[str]] = Query(default=None),
):
    try:
        data = payload.model_dump(exclude={"alpha", "case_id", "ground_truth_agvhd", "lang"})
        return state["predictor"].find_similar_recipients(
            patient_record=data,
            min_similarity=min_similarity,
            selected_features=selected_features,
            exclude_case_id=payload.case_id,
            lang=payload.lang,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/empirical-support")
def get_empirical_support(
    payload: PatientDonorInput,
    min_recipient_sim: float = Query(default=0.75, ge=0.50, le=0.99),
    min_donor_sim: float = Query(default=0.75, ge=0.50, le=0.99),
    selected_features: Optional[list[str]] = Query(default=None),
):
    try:
        data = payload.model_dump(exclude={"alpha", "case_id", "ground_truth_agvhd", "lang"})
        return state["predictor"].evaluate_empirical_support(
            patient_record=data,
            min_recipient_sim=min_recipient_sim,
            min_donor_sim=min_donor_sim,
            selected_recipient_features=selected_features,
            exclude_case_id=payload.case_id,
            lang=payload.lang,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent/consult")
def consult_clinical_agent(req: AgentConsultRequest):
    try:
        resolved_lang = req.lang or req.patient.lang
        patient_data = req.patient.model_dump(exclude={"alpha", "case_id", "ground_truth_agvhd", "lang"})
        return state["agent"].run(
            patient_record=patient_data,
            user_message=req.message,
            chat_history=req.chat_history,
            mode=req.mode,
            provider=req.provider,
            api_key=req.api_key,
            model_name=req.model_name,
            case_id=req.patient.case_id,
            lang=resolved_lang,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))