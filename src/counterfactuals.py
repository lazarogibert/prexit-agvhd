import itertools
import pandas as pd
from src.inference import ConformalAGvHDPredictor

ACTIONABLE_DONOR_SPACE = {
    "HLA_match": [1.0, 0.9, 0.8],
    "HLA_mismatch": ["matched", "mismatched"],
    "stem_cell_source": ["bone_marrow", "peripheral_blood"],
    "donor_age_below_35": ["yes", "no"],
    "donor_CMV": ["absent", "present"],
    "donor_ABO": ["0", "A", "B", "AB"],
}

DONOR_LABELS = {
    "es": {
        "HLA_match": "Compatibilidad HLA",
        "HLA_mismatch": "Disparidad HLA",
        "stem_cell_source": "Fuente células madre",
        "donor_age_below_35": "Donante < 35 años",
        "donor_CMV": "Serología CMV donante",
        "donor_ABO": "Grupo ABO donante",
    },
    "en": {
        "HLA_match": "HLA match",
        "HLA_mismatch": "HLA mismatch",
        "stem_cell_source": "Stem cell source",
        "donor_age_below_35": "Donor < 35 yrs",
        "donor_CMV": "Donor CMV serostatus",
        "donor_ABO": "Donor ABO group",
    },
}

VAL_TRANSLATIONS = {
    "es": {
        "matched": "Compatible",
        "mismatched": "Incompatible",
        "bone_marrow": "Médula ósea",
        "peripheral_blood": "Sangre periférica",
        "yes": "Sí (<35a)",
        "no": "No (≥35a)",
        "absent": "Negativo",
        "present": "Positivo",
    },
    "en": {
        "matched": "Matched",
        "mismatched": "Mismatched",
        "bone_marrow": "Bone marrow",
        "peripheral_blood": "Peripheral blood",
        "yes": "Yes (<35y)",
        "no": "No (≥35y)",
        "absent": "Negative",
        "present": "Positive",
    },
}


def _fmt_donor_val(col: str, val, lang: str = "es") -> str:
    loc = lang if lang in VAL_TRANSLATIONS else "es"
    if col == "HLA_match":
        return f"{int(round(float(val) * 10))}/10"
    return VAL_TRANSLATIONS[loc].get(str(val), str(val))


def find_conformal_donor_counterfactuals(
    patient_record: dict,
    predictor: ConformalAGvHDPredictor,
    alpha_0: float = 0.10,
    alpha_1: float = 0.05,
    alpha: float | None = None,
    top_k: int = 5,
    lang: str = "es",
) -> dict:
    if alpha is not None:
        alpha_0 = alpha
        alpha_1 = alpha

    loc = lang if lang in DONOR_LABELS else "es"
    labels_map = DONOR_LABELS[loc]

    df_current = pd.DataFrame([patient_record])
    current_pred = predictor.predict_batch(df_current, alpha_0=alpha_0, alpha_1=alpha_1)[0]

    keys = list(ACTIONABLE_DONOR_SPACE.keys())
    grid = list(itertools.product(*(ACTIONABLE_DONOR_SPACE[k] for k in keys)))

    candidates = []
    for combo in grid:
        cand = patient_record.copy()
        changes_loc = []
        sparsity = 0
        for k, v in zip(keys, combo):
            if cand[k] != v:
                sparsity += 1
                lbl = labels_map.get(k, k)
                changes_loc.append(
                    f"{lbl}: {_fmt_donor_val(k, cand[k], loc)} → {_fmt_donor_val(k, v, loc)}"
                )
            cand[k] = v

        # Evitar inconsistencia clínica: HLA 10/10 no puede ser mismatched
        if cand["HLA_match"] == 1.0 and cand["HLA_mismatch"] == "mismatched":
            continue

        cand["_changes"] = changes_loc
        cand["_sparsity"] = sparsity
        candidates.append(cand)

    df_cands = pd.DataFrame(candidates)
    preds = predictor.predict_batch(df_cands, alpha_0=alpha_0, alpha_1=alpha_1)

    safe_counterfactuals = []
    for cand, pred in zip(candidates, preds):
        if pred["prediction_set"] == [0] and cand["_sparsity"] > 0:
            safe_counterfactuals.append({
                "prob_agvhd": pred["prob_agvhd"],
                "risk_reduction": round(current_pred["prob_agvhd"] - pred["prob_agvhd"], 4),
                "prediction_set": pred["prediction_set"],
                "clinical_status": pred["clinical_status"],
                "sparsity": cand["_sparsity"],
                "donor_changes": cand["_changes"],
                "donor_changes_es": cand["_changes"],
                "candidate_profile": {k: cand[k] for k in keys},
            })

    safe_counterfactuals.sort(key=lambda x: (x["sparsity"], x["prob_agvhd"]))

    return {
        "current_assessment": current_pred,
        "total_candidates_evaluated": len(candidates),
        "certified_safe_donors_found": len(safe_counterfactuals),
        "recommendations": safe_counterfactuals[:top_k],
    }