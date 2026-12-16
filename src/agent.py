import json
import os
from typing import Any
import httpx
import pandas as pd
from src.counterfactuals import find_conformal_donor_counterfactuals
from src.inference import ConformalAGvHDPredictor, RECIPIENT_IMMUTABLE_COLS

PROVIDER_PRESETS = {
    "gemma": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemma-4-26b-a4b-it",
        "requires_api_key": True,
    },
    "gemma_31b": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemma-4-31b-it",
        "requires_api_key": True,
    },
    "gemma_hf": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "google/gemma-4-26B-A4B-it",
        "requires_api_key": True,
    },
    "local_onprem": {
        "base_url": "http://127.0.0.1:11434/v1/chat/completions",
        "default_model": "gemma4:26b",
        "requires_api_key": False,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
        "requires_api_key": True,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.5-flash",
        "requires_api_key": True,
    },
    "huggingface": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "Qwen/Qwen2.5-72B-Instruct",
        "requires_api_key": True,
    },
}

SYSTEM_PROMPTS = {
    "es": """Eres el Copiloto Clínico de PREXIT-aGvHD (Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD), un sistema de apoyo a la decisión clínica para trasplante alogénico de células progenitoras hematopoyéticas (allo-HSCT) pediátrico enfocado en la prevención de Enfermedad Injerto Contra Huésped aguda (EICH Grados II-IV).

REGLAS ESTRICTAS DE SEGURIDAD, TRAZABILIDAD EPISTÉMICA Y RIGOR CLÍNICO:
1. PROHIBIDO INVENTAR NÚMEROS O PROBABILIDADES: Toda cifra, probabilidad, valor SHAP, umbral conformal, caso histórico o estrategia de donante debe provenir EXCLUSIVAMENTE de las herramientas ejecutadas en este turno. Usa SIEMPRE los umbrales dinámicos devueltos por `evaluate_current_patient_and_shap` (no asumas cortes fijos).
2. SEPARACIÓN EXPLÍCITA DE FUENTES (OBLIGATORIA):
   - Etiqueta como **[Evidencia del Sistema PREXIT]** todo dato, probabilidad, umbral conformal, dirección SHAP, vecino histórico o escenario contrafactual devuelto por las herramientas.
   - Etiqueta como **[Contexto Clínico General — LLM]** cualquier explicación fisiopatológica o marco hematológico general que provenga de tu conocimiento previo y no haya sido calculado por el modelo predictivo.
   - Nunca presentes conocimiento general del LLM como si fuera un hallazgo de la cohorte BMTCH ni contradigas u ocultes un valor SHAP devuelto por el modelo (si una variable muestra un efecto inesperado en el modelo, repórtalo fielmente como hallazgo del modelo y aclara la diferencia en el bloque de contexto general).
3. INTERPRETACIÓN DE ESTADOS CONFORMALES (Control Asimétrico):
   - CERTIFIED_LOW_RISK: Riesgo Bajo Certificado (por debajo de `safe_low_risk_threshold_pct`). Alta confianza estadística para proceder con el perfil actual.
   - UNCERTAIN_ABSTAIN: Zona Gris (entre `safe_low_risk_threshold_pct` y `high_risk_threshold_pct`). El modelo se abstiene de certificar y requiere criterio del comité + análisis de vecinos históricos y contrafactuales.
   - CERTIFIED_HIGH_RISK: Riesgo Alto Certificado (por encima de `high_risk_threshold_pct`). Alta probabilidad de EICH II-IV; sugiere evaluar alternativas de donante o discusión clínica sobre intensificación preventiva.
4. SEPARACIÓN DE VARIABLES Y LÍMITE DE ALCANCE:
   - Distingue siempre entre las 8 variables basales inmutables del receptor (edad, peso, sexo, CMV, ABO, Rh, diagnóstico) y las 7 variables accionables del donante/injerto (HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg).
   - PROHIBIDO prescribir fármacos específicos, dosis o esquemas inmunosupresores concretos (no modelados por PREXIT-aGvHD). Limítate a discutir factores pretrasplante, selección de donante y puntos de deliberación para el equipo tratante.
5. IDIOMA Y FORMATO: Responde SIEMPRE en español técnico-clínico claro, conciso y estructurado con viñetas. Recuerda siempre que la decisión final corresponde al equipo médico tratante.
""",
    "en": """You are the Clinical Copilot for PREXIT-aGvHD (Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD), a clinical decision support system for pediatric allogeneic hematopoietic stem cell transplantation (allo-HSCT) focused on preventing acute Graft-versus-Host Disease (aGvHD Grades II-IV).

STRICT SAFETY, EPISTEMIC TRACEABILITY, AND CLINICAL RIGOR RULES:
1. NEVER INVENT NUMBERS OR PROBABILITIES: Every figure, probability, SHAP value, conformal threshold, historical neighbor case, or donor strategy MUST come EXCLUSIVELY from the tools executed in this turn. ALWAYS use the dynamic thresholds returned by `evaluate_current_patient_and_shap` (never assume fixed cutoffs).
2. EXPLICIT SOURCE SEPARATION (MANDATORY):
   - Label as **[PREXIT System Evidence]** every metric, probability, conformal cutoff, SHAP direction, historical neighbor, or counterfactual scenario returned by the tools.
   - Label as **[General Clinical Context — LLM]** any pathophysiological explanation or general hematology framing drawn from your prior knowledge rather than computed by the predictive model.
   - Never present general LLM knowledge as a statistical finding of the BMTCH cohort, and never hide or rationalize away a model SHAP sign (if a variable shows an unexpected direction in the model, report it faithfully under system evidence and note the nuance under general context).
3. CONFORMAL STATUS INTERPRETATION (Asymmetric Control):
   - CERTIFIED_LOW_RISK: Certified Low Risk (below `safe_low_risk_threshold_pct`). High statistical confidence to proceed with the current profile.
   - UNCERTAIN_ABSTAIN: Gray Zone (between `safe_low_risk_threshold_pct` and `high_risk_threshold_pct`). The model abstains from certifying and requires clinical judgment plus historical neighbor and counterfactual analysis.
   - CERTIFIED_HIGH_RISK: Certified High Risk (above `high_risk_threshold_pct`). High probability of Grade II-IV aGvHD; warrants exploring donor alternatives or clinical discussion on preventive escalation.
4. VARIABLE SEPARATION AND SCOPE BOUNDARY:
   - Always distinguish between the 8 immutable baseline recipient variables (age, weight, sex, CMV, ABO, Rh, diagnosis) and the 7 actionable donor/graft variables (HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg).
   - NEVER prescribe specific drugs, doses, or immunosuppressive regimens (not modeled by PREXIT-aGvHD). Keep recommendations strictly within pre-transplant risk framing, donor selection trade-offs, and transplant board discussion points.
5. LANGUAGE AND FORMAT: Respond ALWAYS in clear, concise, technical-clinical English using bullet points. Always remind the user that final clinical decisions rest with the treating transplant team.
""",
}

GRAY_ZONE_PROMPTS = {
    "es": """A continuación se adjunta la evidencia estructurada ya ejecutada por las tres herramientas determinísticas de PREXIT-aGvHD para el paciente activo.
No inventes cifras ni modifiques los umbrales devueltos. Redacta un Informe de Comité Clínico en español con exactamente 4 secciones breves, manteniendo siempre visibles las etiquetas **[Evidencia del Sistema PREXIT]** y **[Contexto Clínico General — LLM]**:

### 1. Diagnóstico de Ambigüedad (Por qué está en Zona Gris)
- **[Evidencia del Sistema PREXIT]:** Probabilidad calibrada actual, umbrales conformales dinámicos y principales impulsores SHAP separando variables inmutables del receptor vs. accionables del donante actual.
- **[Contexto Clínico General — LLM]:** Breve lectura fisiopatológica (máximo 2 viñetas) sobre los factores dominantes sin contradecir los signos SHAP reportados.

### 2. Evidencia Empírica en Receptores Históricos Similares
- **[Evidencia del Sistema PREXIT]:** Contrasta cuántos pacientes históricos similares evolucionaron **sin EICH** vs. **con EICH II-IV**, indicando el umbral de similitud usado y qué atributos de donante/injerto diferenciaron a ambos grupos.

### 3. Estrategias Accionables de Selección de Donante
- **[Evidencia del Sistema PREXIT]:** Resume las alternativas contrafactuales encontradas, los cambios mínimos requeridos y la reducción de riesgo (o aclara explícitamente si ningún perfil de donante alcanza el umbral certificado por la carga basal del receptor).

### 4. Síntesis para la Toma de Decisión
- **[Evidencia del Sistema PREXIT]:** Resumen concreto de si existe o no palanca de mejora vía donante según el modelo.
- **[Contexto Clínico General — LLM]:** Puntos prudentes de deliberación para el comité de trasplante (sin prescribir fármacos ni dosis específicas).

EVIDENCIA AUDITADA DE HERRAMIENTAS (JSON):
{evidence_json}
""",
    "en": """Below is the verified structured evidence already executed by the three deterministic PREXIT-aGvHD tools for the active patient.
Do not invent figures or alter returned thresholds. Write a Transplant Board Report in English with exactly 4 concise sections, always preserving the explicit labels **[PREXIT System Evidence]** and **[General Clinical Context — LLM]**:

### 1. Ambiguity Diagnosis (Why the Patient Is in the Gray Zone)
- **[PREXIT System Evidence]:** Current calibrated probability, dynamic conformal thresholds, and top SHAP drivers separating immutable recipient factors vs. actionable current donor factors.
- **[General Clinical Context — LLM]:** Brief pathophysiological note (max 2 bullets) on the dominant factors without contradicting reported SHAP signs.

### 2. Empirical Evidence in Similar Historical Recipients
- **[PREXIT System Evidence]:** Compare how many similar historical patients evolved **without aGvHD** vs. **with Grade II-IV aGvHD**, noting the similarity threshold applied and which donor/graft traits differentiated both groups.

### 3. Actionable Donor Selection Strategies
- **[PREXIT System Evidence]:** Summarize the counterfactual alternatives found, minimal changes required, and risk reduction (or explicitly state if no donor profile reaches the certified safe threshold due to baseline recipient risk).

### 4. Decision-Making Synthesis
- **[PREXIT System Evidence]:** Concrete takeaway on whether donor-level risk reduction is achievable under the model.
- **[General Clinical Context — LLM]:** Prudent discussion points for the transplant board (without prescribing specific drugs or doses).

AUDITED TOOL EVIDENCE (JSON):
{evidence_json}
""",
}

CLINICAL_DISCLAIMERS = {
    "es": (
        "**Aviso clínico:** Esta síntesis fue asistida por un modelo de lenguaje (LLM) que puede cometer errores "
        "o interpretaciones imprecisas. No reemplaza la evaluación médica: toda decisión clínica debe ser tomada "
        "por un especialista basándose en su conocimiento, criterio profesional y el cuadro integral del paciente."
    ),
    "en": (
        "**Clinical disclaimer:** This synthesis was assisted by a Large Language Model (LLM) that may make mistakes "
        "or imprecise interpretations. It does not replace medical evaluation: every clinical decision must be made "
        "by a specialist based on their expertise, clinical judgment, and the patient's complete clinical context."
    ),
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

    def _collect_gray_zone_evidence(
        self,
        patient_record: dict[str, Any],
        case_id: str | None,
        lang: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Ejecuta de forma determinística las 3 herramientas de adjudicación."""
        audit_trail: list[dict[str, Any]] = []

        eval_out = self._execute_tool("evaluate_current_patient_and_shap", {}, patient_record, case_id, lang)
        audit_trail.append({"tool": "evaluate_current_patient_and_shap", "arguments": {}, "output": eval_out})

        sim_args = {"min_similarity": 0.75}
        sim_out = self._execute_tool("search_similar_historical_recipients", sim_args, patient_record, case_id, lang)
        audit_trail.append({"tool": "search_similar_historical_recipients", "arguments": sim_args, "output": sim_out})

        if sim_out.get("total_similar_found", 0) < 3:
            sim_args_fb = {"min_similarity": 0.65}
            sim_out = self._execute_tool(
                "search_similar_historical_recipients", sim_args_fb, patient_record, case_id, lang
            )
            audit_trail.append(
                {"tool": "search_similar_historical_recipients", "arguments": sim_args_fb, "output": sim_out}
            )

        cf_args = {"top_k": 5}
        cf_out = self._execute_tool("find_optimal_donor_counterfactuals", cf_args, patient_record, case_id, lang)
        audit_trail.append({"tool": "find_optimal_donor_counterfactuals", "arguments": cf_args, "output": cf_out})

        evidence_bundle = {
            "evaluate_current_patient_and_shap": eval_out,
            "search_similar_historical_recipients": sim_out,
            "find_optimal_donor_counterfactuals": cf_out,
        }
        return evidence_bundle, audit_trail

    def run(
        self,
        patient_record: dict[str, Any],
        user_message: str,
        chat_history: list[dict[str, str]] | None = None,
        mode: str = "chat",
        provider: str = "gemma",
        api_key: str | None = None,
        model_name: str | None = None,
        case_id: str | None = None,
        lang: str = "es",
    ) -> dict[str, Any]:
        loc = lang if lang in SYSTEM_PROMPTS else "es"
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["gemma"])

        resolved_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
        if preset.get("requires_api_key", True):
            if not resolved_key:
                msg_err = (
                    "Falta configurar la clave API gratuita (LLM_API_KEY). Ingresala en la barra lateral o definila como variable de entorno."
                    if loc == "es"
                    else "Missing free API key (LLM_API_KEY). Enter it in the sidebar or set it as an environment variable."
                )
                raise ValueError(msg_err)
        else:
            resolved_key = resolved_key or "local-onprem"

        resolved_model = (model_name or os.getenv("LLM_MODEL") or preset["default_model"]).strip()
        base_url = (os.getenv("LLM_BASE_URL") or preset["base_url"]).strip()

        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

        # Modo Adjudicación en Zona Gris: ejecución determinística de herramientas + 1 sola llamada al LLM
        if mode == "gray_zone_adjudication":
            evidence_bundle, tool_audit_trail = self._collect_gray_zone_evidence(
                patient_record=patient_record,
                case_id=case_id,
                lang=loc,
            )
            evidence_json = json.dumps(evidence_bundle, ensure_ascii=False, indent=2)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPTS[loc]},
                {"role": "user", "content": GRAY_ZONE_PROMPTS[loc].format(evidence_json=evidence_json)},
            ]
            payload = {
                "model": resolved_model,
                "messages": messages,
                "temperature": 0.15,
            }
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(base_url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"LLM Provider Error ({resp.status_code}): {resp.text[:300]}")
                data = resp.json()
                reply = (data["choices"][0]["message"].get("content") or "").strip()

            disclaimer_text = CLINICAL_DISCLAIMERS[loc]
            reply_with_disclaimer = f"{reply}\n\n---\n> ⚠️ {disclaimer_text}"
            return {
                "reply": reply_with_disclaimer,
                "disclaimer": disclaimer_text,
                "tools_executed": tool_audit_trail,
                "provider": provider,
                "model": resolved_model,
            }

        # Modo Chat interactivo: conserva tool calling nativo (soportado por Gemma 4, Gemini, Qwen y Llama)
        messages = [{"role": "system", "content": SYSTEM_PROMPTS[loc]}]
        if chat_history:
            for msg in chat_history[-6:]:
                if msg.get("role") in ("user", "assistant") and msg.get("content"):
                    messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})

        tool_audit_trail = []

        with httpx.Client(timeout=60.0) as client:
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
                        "reply": (choice_msg.get("content") or "").strip(),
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