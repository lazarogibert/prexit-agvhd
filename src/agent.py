import json
import os
from typing import Any
import httpx
import pandas as pd
from src.counterfactuals import find_conformal_donor_counterfactuals
from src.inference import ConformalAGvHDPredictor, RECIPIENT_IMMUTABLE_COLS

PROVIDER_PRESETS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.5-flash",
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "Qwen/Qwen2.5-72B-Instruct",
    },
}

SYSTEM_PROMPTS = {
    "es": """Eres el Copiloto Clínico de PREXIT-aGvHD (Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD), un sistema de apoyo a la decisión clínica para trasplante alogénico de células progenitoras hematopoyéticas (allo-HSCT) pediátrico enfocado en la prevención de Enfermedad Injerto Contra Huésped aguda (EICH Grados II-IV).

REGLAS ESTRICTAS DE SEGURIDAD Y RIGOR CLÍNICO:
1. PROHIBIDO INVENTAR NÚMEROS O PROBABILIDADES: Toda cifra, probabilidad, valor SHAP, umbral conformal, caso histórico o estrategia de donante debe provenir EXCLUSIVAMENTE de las herramientas ejecutadas en este turno.
2. INTERPRETACIÓN DE UMBRALES CONFORMALES (Control Asimétrico α1=0.05, α0=0.10):
   - CERTIFIED_LOW_RISK: Riesgo Bajo Certificado (< 38.9%). Alta confianza para proceder con el donante.
   - UNCERTAIN_ABSTAIN: Zona Gris (38.9% a 74.9%). Solapamiento clínico; el modelo se abstiene de certificar y requiere criterio clínico + análisis de vecinos históricos y contrafactuales.
   - CERTIFIED_HIGH_RISK: Riesgo Alto Certificado (> 74.9%). Alta probabilidad de EICH II-IV; se recomienda buscar alternativa de donante o intensificar profilaxis.
3. SEPARACIÓN DE VARIABLES: Distingue siempre entre las 8 variables basales inmutables del receptor (edad, peso, sexo, CMV, ABO, Rh, diagnóstico) y las 7 variables accionables del donante/injerto (HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg).
4. IDIOMA Y FORMATO: Responde SIEMPRE en español técnico-clínico claro, conciso y estructurado con viñetas. Recuerda siempre que la decisión final corresponde al equipo médico tratante.
""",
    "en": """You are the Clinical Copilot for PREXIT-aGvHD (Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD), a clinical decision support system for pediatric allogeneic hematopoietic stem cell transplantation (allo-HSCT) focused on preventing acute Graft-versus-Host Disease (aGvHD Grades II-IV).

STRICT SAFETY AND CLINICAL RIGOR RULES:
1. NEVER INVENT NUMBERS OR PROBABILITIES: Every figure, probability, SHAP value, conformal threshold, historical neighbor case, or donor strategy MUST come EXCLUSIVELY from the tools executed in this turn.
2. CONFORMAL THRESHOLD INTERPRETATION (Asymmetric Control α1=0.05, α0=0.10):
   - CERTIFIED_LOW_RISK: Certified Low Risk (< 38.9%). High confidence to proceed with the current donor.
   - UNCERTAIN_ABSTAIN: Gray Zone (38.9% to 74.9%). Clinical overlap; the model abstains from certifying and requires clinical judgment plus historical neighbor and counterfactual analysis.
   - CERTIFIED_HIGH_RISK: Certified High Risk (> 74.9%). High probability of Grade II-IV aGvHD; searching for an alternative donor or intensifying prophylaxis is advised.
3. VARIABLE SEPARATION: Always distinguish between the 8 immutable baseline recipient variables (age, weight, sex, CMV, ABO, Rh, diagnosis) and the 7 actionable donor/graft variables (HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg).
4. LANGUAGE AND FORMAT: Respond ALWAYS in clear, concise, technical-clinical English using bullet points. Always remind the user that final clinical decisions rest with the treating transplant team.
""",
}

GRAY_ZONE_PROMPTS = {
    "es": """Ejecuta un protocolo estructurado de ADJUDICACIÓN CLÍNICA DE ZONA GRIS para el paciente activo.
Debes llamar obligatoriamente a las tres herramientas disponibles en paralelo o secuencia:
1. `evaluate_current_patient_and_shap` (para descomponer el riesgo entre factores inmutables del receptor y factores accionables del donante actual).
2. `search_similar_historical_recipients` con `min_similarity=0.75` (y si devuelve menos de 3 casos en total, vuelve a llamarla con `min_similarity=0.65` para tener evidencia empírica suficiente).
3. `find_optimal_donor_counterfactuals` (para verificar si algún cambio de donante logra sacar al paciente de la Zona Gris hacia Riesgo Bajo Certificado).

Con esos datos exactos, redacta un Informe de Comité Clínico en español con exactamente 4 secciones breves:
### 1. Diagnóstico de Ambigüedad (Por qué está en Zona Gris)
Explica la probabilidad actual, los umbrales conformales y qué impulsores SHAP empujan el riesgo hacia arriba o hacia abajo (separando receptor vs. donante).
### 2. Evidencia Empírica en Receptores Históricos Similares
Compara cuántos pacientes históricos similares evolucionaron **sin EICH** vs. **con EICH II-IV**, destacando qué características de donante/injerto diferenciaron a los casos sin EICH de los que sí desarrollaron la complicación.
### 3. Estrategias Accionables de Selección de Donante
Resume las alternativas contrafactuales encontradas y cuánto reducen el riesgo (o aclara explícitamente si ningún perfil de donante alcanza el umbral certificado por la carga basal del receptor).
### 4. Síntesis para la Toma de Decisión
Sugerencia práctica y prudente para el equipo de trasplante.
""",
    "en": """Execute a structured GRAY-ZONE CLINICAL ADJUDICATION protocol for the active patient.
You MUST call all three available tools in parallel or sequence:
1. `evaluate_current_patient_and_shap` (to decompose risk between immutable recipient factors and actionable current donor factors).
2. `search_similar_historical_recipients` with `min_similarity=0.75` (and if fewer than 3 total cases are returned, call it again with `min_similarity=0.65` to gather sufficient empirical evidence).
3. `find_optimal_donor_counterfactuals` (to check whether any donor modification moves the patient out of the Gray Zone into Certified Low Risk).

Using those exact outputs, write a Tumor/Transplant Board Report in English with exactly 4 concise sections:
### 1. Ambiguity Diagnosis (Why the Patient Is in the Gray Zone)
Explain the current probability, conformal thresholds, and which SHAP drivers push risk up or down (separating recipient vs. donor).
### 2. Empirical Evidence in Similar Historical Recipients
Compare how many similar historical patients evolved **without aGvHD** vs. **with Grade II-IV aGvHD**, highlighting which donor/graft characteristics differentiated aGvHD-free cases from positive cases.
### 3. Actionable Donor Selection Strategies
Summarize the counterfactual alternatives found and their risk reduction (or explicitly state if no donor profile reaches the certified safe threshold due to baseline recipient risk).
### 4. Decision-Making Synthesis
Practical, prudent recommendation for the transplant team.
""",
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "evaluate_current_patient_and_shap",
            "description": (
                "Evaluates the current patient with the monotonic ONNX model, returning calibrated Grade II-IV aGvHD probability, "
                "conformal classification (Low Risk, Gray Zone, or High Risk), and local SHAP values across all 15 features."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_similar_historical_recipients",
            "description": (
                "Searches similar historical patients in the training cohort (143 cases) comparing exclusively the 8 immutable "
                "baseline recipient features, and splits outcomes into Without aGvHD vs. With Grade II-IV aGvHD showing the donor used."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_similarity": {
                        "type": "number",
                        "description": "Minimum Gower similarity threshold between 0.50 and 0.95 (default 0.75).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_optimal_donor_counterfactuals",
            "description": (
                "Evaluates feasible donor/graft combinations while holding the 8 recipient variables fixed, identifying minimal-change "
                "strategies that lower aGvHD probability into Certified Low Risk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of strategies to return (between 1 and 8).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_custom_donor_scenario",
            "description": (
                "Simulates a hypothetical scenario by modifying one or more actionable donor/graft variables "
                "(HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg) "
                "and compares the new probability and SHAP values against the original donor."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "HLA_match": {"type": "number", "enum": [1.0, 0.9, 0.8, 0.7]},
                    "HLA_mismatch": {"type": "string", "enum": ["matched", "mismatched"]},
                    "stem_cell_source": {"type": "string", "enum": ["bone_marrow", "peripheral_blood"]},
                    "donor_age_below_35": {"type": "string", "enum": ["yes", "no"]},
                    "donor_CMV": {"type": "string", "enum": ["absent", "present"]},
                    "donor_ABO": {"type": "string", "enum": ["0", "A", "B", "AB"]},
                    "CD34_x1e6_per_kg": {"type": "number"},
                },
                "required": [],
            },
        },
    },
]


class ClinicalDecisionAgent:
    def __init__(self, predictor: ConformalAGvHDPredictor):
        self.predictor = predictor

    def _execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        patient_record: dict[str, Any],
        case_id: str | None = None,
        lang: str = "es",
    ) -> dict[str, Any]:
        if tool_name == "evaluate_current_patient_and_shap":
            pred = self.predictor.predict_batch(pd.DataFrame([patient_record]))[0]
            shap_res = self.predictor.explain_patient_shap(patient_record, lang=lang)
            recipient_drivers = [
                f for f in shap_res["active_features"] if f["feature_key"] in RECIPIENT_IMMUTABLE_COLS
            ]
            donor_drivers = [
                f for f in shap_res["active_features"] if f["feature_key"] not in RECIPIENT_IMMUTABLE_COLS
            ]
            return {
                "prob_agvhd_pct": round(pred["prob_agvhd"] * 100.0, 1),
                "clinical_status": pred["clinical_status"],
                "safe_low_risk_threshold_pct": round(pred["thresholds"]["high_risk_cutoff"] * 100.0, 1),
                "high_risk_threshold_pct": round(pred["thresholds"]["low_risk_cutoff"] * 100.0, 1),
                "cohort_baseline_risk_pct": round(shap_res["base_probability"] * 100.0, 1),
                "top_recipient_immutable_shap": recipient_drivers[:5],
                "top_donor_actionable_shap": donor_drivers[:5],
            }

        if tool_name == "search_similar_historical_recipients":
            min_sim = float(args.get("min_similarity", 0.75))
            min_sim = max(0.50, min(0.95, min_sim))
            sim = self.predictor.find_similar_recipients(
                patient_record=patient_record,
                min_similarity=min_sim,
                exclude_case_id=case_id,
                lang=lang,
            )
            return {
                "min_similarity_pct": sim["min_similarity_pct"],
                "total_similar_found": sim["total_similar_found"],
                "cohort_pool_size": sim["cohort_pool_size"],
                "outcome_no_agvhd": {
                    "count": sim["no_agvhd"]["count"],
                    "pct": sim["no_agvhd"]["pct"],
                    "top_examples": sim["no_agvhd"]["cases"][:5],
                },
                "outcome_yes_agvhd_grade_II_IV": {
                    "count": sim["yes_agvhd"]["count"],
                    "pct": sim["yes_agvhd"]["pct"],
                    "top_examples": sim["yes_agvhd"]["cases"][:5],
                },
            }

        if tool_name == "find_optimal_donor_counterfactuals":
            top_k = int(args.get("top_k", 5))
            cf = find_conformal_donor_counterfactuals(
                patient_record=patient_record,
                predictor=self.predictor,
                top_k=max(1, min(8, top_k)),
                lang=lang,
            )
            return {
                "current_prob_pct": round(cf["current_assessment"]["prob_agvhd"] * 100.0, 1),
                "current_status": cf["current_assessment"]["clinical_status"],
                "certified_safe_donors_found": cf["certified_safe_donors_found"],
                "recommendations": [
                    {
                        "new_prob_pct": round(r["prob_agvhd"] * 100.0, 1),
                        "risk_reduction_pts": round(r["risk_reduction"] * 100.0, 1),
                        "sparsity_changes": r["sparsity"],
                        "changes_required": r["donor_changes"],
                    }
                    for r in cf["recommendations"]
                ],
            }

        if tool_name == "simulate_custom_donor_scenario":
            sim_record = dict(patient_record)
            allowed_donor_keys = {
                "HLA_match",
                "HLA_mismatch",
                "stem_cell_source",
                "donor_age_below_35",
                "donor_CMV",
                "donor_ABO",
                "CD34_x1e6_per_kg",
            }
            applied_changes = {}
            for k, v in args.items():
                if k in allowed_donor_keys and v is not None:
                    sim_record[k] = v
                    applied_changes[k] = v

            if sim_record["HLA_match"] == 1.0 and sim_record["HLA_mismatch"] == "mismatched":
                sim_record["HLA_mismatch"] = "matched"
                applied_changes["HLA_mismatch"] = "matched"

            orig_pred = self.predictor.predict_batch(pd.DataFrame([patient_record]))[0]
            new_pred = self.predictor.predict_batch(pd.DataFrame([sim_record]))[0]
            new_shap = self.predictor.explain_patient_shap(sim_record, lang=lang)

            return {
                "applied_donor_changes": applied_changes,
                "original_prob_pct": round(orig_pred["prob_agvhd"] * 100.0, 1),
                "simulated_prob_pct": round(new_pred["prob_agvhd"] * 100.0, 1),
                "delta_prob_pts": round((new_pred["prob_agvhd"] - orig_pred["prob_agvhd"]) * 100.0, 1),
                "simulated_clinical_status": new_pred["clinical_status"],
                "top_shap_after_simulation": new_shap["active_features"][:6],
            }

        return {"error": f"Unknown tool: {tool_name}"}

    def run(
        self,
        patient_record: dict[str, Any],
        user_message: str,
        chat_history: list[dict[str, str]] | None = None,
        mode: str = "chat",
        provider: str = "groq",
        api_key: str | None = None,
        model_name: str | None = None,
        case_id: str | None = None,
        lang: str = "es",
    ) -> dict[str, Any]:
        loc = lang if lang in SYSTEM_PROMPTS else "es"
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["groq"])
        resolved_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
        if not resolved_key:
            msg_err = (
                "Falta configurar la clave API gratuita (LLM_API_KEY). Ingresala en la barra lateral o definila como variable de entorno."
                if loc == "es"
                else "Missing free API key (LLM_API_KEY). Enter it in the sidebar or set it as an environment variable."
            )
            raise ValueError(msg_err)

        resolved_model = (model_name or os.getenv("LLM_MODEL") or preset["default_model"]).strip()
        base_url = os.getenv("LLM_BASE_URL", preset["base_url"]).strip()

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPTS[loc]}]
        if chat_history and mode == "chat":
            for msg in chat_history[-6:]:
                if msg.get("role") in ("user", "assistant") and msg.get("content"):
                    messages.append({"role": msg["role"], "content": msg["content"]})

        effective_prompt = GRAY_ZONE_PROMPTS[loc] if mode == "gray_zone_adjudication" else user_message
        messages.append({"role": "user", "content": effective_prompt})

        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

        tool_audit_trail: list[dict[str, Any]] = []

        with httpx.Client(timeout=45.0) as client:
            for _ in range(5):
                payload = {
                    "model": resolved_model,
                    "messages": messages,
                    "tools": TOOLS_SCHEMA,
                    "tool_choice": "auto",
                    "temperature": 0.15,
                }
                resp = client.post(base_url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"LLM Provider Error ({resp.status_code}): {resp.text[:300]}")

                data = resp.json()
                choice_msg = data["choices"][0]["message"]
                tool_calls = choice_msg.get("tool_calls") or []

                if not tool_calls:
                    return {
                        "reply": choice_msg.get("content", "").strip(),
                        "tools_executed": tool_audit_trail,
                        "provider": provider,
                        "model": resolved_model,
                    }

                messages.append(choice_msg)

                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        parsed_args = {}

                    tool_output = self._execute_tool(
                        tool_name=fn_name,
                        args=parsed_args,
                        patient_record=patient_record,
                        case_id=case_id,
                        lang=loc,
                    )
                    tool_audit_trail.append({
                        "tool": fn_name,
                        "arguments": parsed_args,
                        "output": tool_output,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    })

        fallback_reply = (
            "Se alcanzó el límite máximo de llamadas a herramientas sin generar una síntesis final."
            if loc == "es"
            else "Maximum tool call limit reached without generating a final synthesis."
        )
        return {
            "reply": fallback_reply,
            "tools_executed": tool_audit_trail,
            "provider": provider,
            "model": resolved_model,
        }