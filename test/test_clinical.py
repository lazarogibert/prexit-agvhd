from unittest.mock import MagicMock, patch
import pandas as pd
from fastapi.testclient import TestClient
from api.main import app
from src.counterfactuals import find_conformal_donor_counterfactuals
from src.inference import ConformalAGvHDPredictor

SAMPLE_PATIENT = {
    "case_id": "BMTCH-TEST-01",
    "recipient_age": 9.6,
    "recipient_gender": "male",
    "recipient_ABO": "A",
    "recipient_rh": "plus",
    "recipient_CMV": "present",
    "recipient_body_mass": 35.0,
    "disease": "Leukemia",
    "disease_group": "malignant",
    "donor_ABO": "A",
    "donor_age_below_35": "no",
    "donor_CMV": "present",
    "stem_cell_source": "peripheral_blood",
    "HLA_match": 0.9,
    "HLA_mismatch": "mismatched",
    "CD34_x1e6_per_kg": 7.2,
}


def test_onnx_conformal_predictor():
    predictor = ConformalAGvHDPredictor("artifacts")
    res = predictor.predict_batch(pd.DataFrame([SAMPLE_PATIENT]))[0]
    assert 0.0 <= res["prob_agvhd"] <= 1.0
    assert res["clinical_status"] in {
        "CERTIFIED_LOW_RISK",
        "CERTIFIED_HIGH_RISK",
        "UNCERTAIN_ABSTAIN",
        "OUT_OF_DISTRIBUTION",
    }
    assert res["class_confidence"] == {"class_0": 0.9, "class_1": 0.95}


def test_local_shap_bilingual_labels():
    predictor = ConformalAGvHDPredictor("artifacts")
    shap_es = predictor.explain_patient_shap(SAMPLE_PATIENT, lang="es")
    shap_en = predictor.explain_patient_shap(SAMPLE_PATIENT, lang="en")
    assert len(shap_es["active_features"]) == 15
    assert len(shap_en["active_features"]) == 15

    labels_es = " ".join(item["active_feature_label"] for item in shap_es["active_features"])
    labels_en = " ".join(item["active_feature_label"] for item in shap_en["active_features"])
    assert "Edad del receptor" in labels_es
    assert "Recipient age" in labels_en

    total_shap = sum(item["shap_value"] for item in shap_en["active_features"])
    assert abs((shap_en["base_probability"] + total_shap) - shap_en["predicted_probability"]) < 0.02


def test_counterfactuals_bilingual_and_immutables():
    predictor = ConformalAGvHDPredictor("artifacts")
    cf_en = find_conformal_donor_counterfactuals(SAMPLE_PATIENT, predictor, top_k=3, lang="en")
    assert cf_en["total_candidates_evaluated"] > 0
    for rec in cf_en["recommendations"]:
        assert rec["prediction_set"] == [0]
        assert rec["risk_reduction"] > 0


def test_recipient_similarity_excludes_self():
    predictor = ConformalAGvHDPredictor("artifacts")
    sim_res = predictor.find_similar_recipients(
        SAMPLE_PATIENT,
        min_similarity=0.50,
        exclude_case_id=SAMPLE_PATIENT["case_id"],
        lang="en",
    )
    all_returned = sim_res["no_agvhd"]["cases"] + sim_res["yes_agvhd"]["cases"]
    assert all(c["case_id"] != SAMPLE_PATIENT["case_id"] for c in all_returned)


def test_fastapi_endpoints_bilingual():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        pred_en = client.post("/predict", json={**SAMPLE_PATIENT, "lang": "en"})
        assert pred_en.status_code == 200
        assert any("Recipient age" in f["active_feature_label"] for f in pred_en.json()["shap_explanation"]["active_features"])

        sim_en = client.post("/similar-patients", params={"min_similarity": 0.65}, json={**SAMPLE_PATIENT, "lang": "en"})
        assert sim_en.status_code == 200
        assert "no_agvhd" in sim_en.json() and "yes_agvhd" in sim_en.json()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Verified clinical synthesis in English.",
                        "tool_calls": [],
                    }
                }
            ]
        }
        mock_client_instance = MagicMock()
        mock_client_instance.post.return_value = mock_response
        mock_client_cm = MagicMock()
        mock_client_cm.__enter__.return_value = mock_client_instance

        with patch("src.agent.httpx.Client", return_value=mock_client_cm):
            agent_resp = client.post(
                "/agent/consult",
                json={
                    "patient": {**SAMPLE_PATIENT, "lang": "en"},
                    "message": "Summarize this case",
                    "mode": "chat",
                    "provider": "groq",
                    "api_key": "dummy-test-key",
                    "lang": "en",
                },
            )
            assert agent_resp.status_code == 200
            assert agent_resp.json()["reply"] == "Verified clinical synthesis in English."