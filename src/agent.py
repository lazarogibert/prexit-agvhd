import json
import os
import time
from typing import Any
import httpx
import pandas as pd
from src.counterfactuals import find_conformal_donor_counterfactuals
from src.inference import (
    ConformalAGvHDPredictor,
    FEATURE_LABELS,
    RECIPIENT_IMMUTABLE_COLS,
)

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

FALLBACK_MODELS = {
    "gemma": ["gemma-4-31b-it", "gemini-2.5-flash"],
    "gemma_31b": ["gemma-4-26b-a4b-it", "gemini-2.5-flash"],
}

STATUS_LABELS = {
    "es": {
        "CERTIFIED_LOW_RISK": "Riesgo Bajo Certificado",
        "CERTIFIED_HIGH_RISK": "Riesgo Alto Certificado",
        "UNCERTAIN_ABSTAIN": "Zona Gris (Incertidumbre)",
        "OUT_OF_DISTRIBUTION": "Perfil Atípico (Fuera de Distribución)",
    },
    "en": {
        "CERTIFIED_LOW_RISK": "Certified Low Risk",
        "CERTIFIED_HIGH_RISK": "Certified High Risk",
        "UNCERTAIN_ABSTAIN": "Gray Zone (Uncertain)",
        "OUT_OF_DISTRIBUTION": "Out-of-Distribution Profile",
    },
}

DONOR_FIELD_LABELS = {
    "es": {
        "HLA_match": "Compatibilidad HLA",
        "HLA_mismatch": "Disparidad HLA",
        "stem_cell_source": "Fuente de células progenitoras",
        "donor_age_below_35": "Edad del donante",
        "donor_CMV": "Serología CMV del donante",
        "donor_ABO": "Grupo ABO del donante",
        "CD34_x1e6_per_kg": "Dosis de células CD34+ (×10⁶/kg)",
    },
    "en": {
        "HLA_match": "HLA match",
        "HLA_mismatch": "HLA mismatch",
        "stem_cell_source": "Stem cell source",
        "donor_age_below_35": "Donor age",
        "donor_CMV": "Donor CMV serostatus",
        "donor_ABO": "Donor ABO group",
        "CD34_x1e6_per_kg": "CD34+ cell dose (×10⁶/kg)",
    },
}

DONOR_VALUE_LABELS = {
    "es": {
        "HLA_match": {1.0: "10/10", 0.9: "9/10", 0.8: "8/10", 0.7: "7/10"},
        "HLA_mismatch": {"matched": "Compatible", "mismatched": "Incompatible"},
        "stem_cell_source": {"bone_marrow": "Médula ósea", "peripheral_blood": "Sangre periférica"},
        "donor_age_below_35": {"yes": "Menor de 35 años", "no": "Mayor o igual a 35 años"},
        "donor_CMV": {"present": "Positivo", "absent": "Negativo"},
    },
    "en": {
        "HLA_match": {1.0: "10/10", 0.9: "9/10", 0.8: "8/10", 0.7: "7/10"},
        "HLA_mismatch": {"matched": "Matched", "mismatched": "Mismatched"},
        "stem_cell_source": {"bone_marrow": "Bone marrow", "peripheral_blood": "Peripheral blood"},
        "donor_age_below_35": {"yes": "Under 35 years", "no": "35 years or older"},
        "donor_CMV": {"present": "Positive", "absent": "Negative"},
    },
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

SYSTEM_PROMPTS = {
    "es": """Eres el Copiloto Clínico de PREXIT-aGvHD, un sistema de apoyo a la decisión clínica para trasplante alogénico de progenitores hematopoyéticos (allo-HSCT) pediátrico enfocado en la prevención de Enfermedad Injerto Contra Huésped aguda (EICH Grados II–IV).

REGLAS ESTRICTAS DE SEGURIDAD, TRAZABILIDAD EPISTÉMICA Y REDACCIÓN CLÍNICA:
1. PROHIBIDO INVENTAR CIFRAS: Toda probabilidad, umbral conformal, aporte SHAP, conteo de casos históricos, respaldo empírico o estrategia de donante debe provenir EXCLUSIVAMENTE de los datos devueltos por las herramientas en este turno. Utiliza siempre los umbrales dinámicos recibidos (no asumas cortes fijos).
2. LENGUAJE MÉDICO NATURAL (PROHIBIDO EXPONER CÓDIGO INTERNO):
   - Tu lector es un médico especialista, NO un programador.
   - PROHIBIDO incluir en tu respuesta nombres internos de variables, claves JSON, nombres de funciones, códigos de estado en mayúsculas o identificadores en inglés/snake_case (nunca escribas términos como "UNCERTAIN_ABSTAIN", "impact_pct", "safe_low_risk_threshold_pct", "high_risk_threshold_pct", "certified_safe_donors_found", "recipient_gender", "stem_cell_source", "peripheral_blood", "alerta_extrapolacion" ni "cambio de esparcimiento").
   - Traduce y redacta todo en español clínico natural (por ejemplo: "Zona Gris", "umbral inferior de riesgo bajo", "fuente de células progenitoras: sangre periférica", "sexo femenino", "1 modificación en el donante").
   - Expresa los aportes SHAP únicamente en puntos porcentuales (por ejemplo: "+4.2 puntos porcentuales" o "-6.8 pts"), sin mostrar decimales crudos adicionales.
   - NO uses notación matemática LaTeX ($...$) para símbolos ni porcentajes; escribe texto plano (por ejemplo: "≥ 75%", "N = 9").
3. SEPARACIÓN EXPLÍCITA DE FUENTES (OBLIGATORIA):
   - Etiqueta como **[Evidencia del Sistema PREXIT]** todo dato, probabilidad, umbral conformal, dirección SHAP, vecino histórico, respaldo empírico o escenario contrafactual devuelto por el motor del sistema.
   - Etiqueta como **[Contexto Clínico General — LLM]** cualquier explicación fisiopatológica o marco hematológico general que provenga de tu conocimiento previo y no haya sido calculado por el modelo predictivo.
   - Nunca presentes conocimiento general del LLM como si fuera un hallazgo de la cohorte BMTCH ni ocultes o racionalices un signo SHAP inesperado (repórtalo fielmente como hallazgo del modelo y aclara el matiz en el bloque de contexto general).
4. INTERPRETACIÓN DE ESTADOS CONFORMALES Y SOPORTE EMPÍRICO:
   - Riesgo Bajo Certificado: por debajo del umbral inferior de seguridad; alta confianza estadística para proceder con el perfil actual.
   - Zona Gris (Incertidumbre): entre ambos umbrales; el modelo se abstiene de certificar y requiere criterio del comité junto con vecinos históricos y contrafactuales.
   - Riesgo Alto Certificado: por encima del umbral superior; alta probabilidad de EICH II–IV, sugiere evaluar alternativas de donante o discusión clínica sobre intensificación preventiva.
   - Si una estrategia contrafactual o simulación manual no tiene precedentes históricos en el cuadrante de soporte (0 casos), advierte explícitamente que la estimación corresponde a una extrapolación del modelo en una región sin casos reales.
5. SEPARACIÓN DE VARIABLES Y LÍMITE DE ALCANCE:
   - Distingue siempre entre las 8 variables basales inmutables del receptor (edad, peso, sexo, serología CMV, grupo ABO, factor Rh, diagnóstico y grupo diagnóstico) y las 7 variables accionables del donante/injerto (compatibilidad HLA, disparidad HLA, fuente de células progenitoras, edad del donante, serología CMV del donante, grupo ABO del donante y dosis de CD34+).
   - PROHIBIDO prescribir fármacos específicos, dosis o esquemas inmunosupresores concretos (no modelados por PREXIT-aGvHD).
6. FORMATO: Responde SIEMPRE en español técnico-clínico claro, conciso y estructurado con viñetas. Recuerda que la decisión final corresponde exclusivamente al equipo médico tratante.
""",
    "en": """You are the Clinical Copilot for PREXIT-aGvHD, a clinical decision support system for pediatric allogeneic hematopoietic stem cell transplantation (allo-HSCT) focused on preventing acute Graft-versus-Host Disease (aGvHD Grades II–IV).

STRICT SAFETY, EPISTEMIC TRACEABILITY, AND CLINICAL WRITING RULES:
1. NEVER INVENT FIGURES: Every probability, conformal threshold, SHAP contribution, historical neighbor count, empirical support count, or donor strategy MUST come EXCLUSIVELY from the tool outputs returned in this turn. Always use the dynamic thresholds provided (never assume fixed cutoffs).
2. PURE CLINICAL LANGUAGE (NEVER EXPOSE INTERNAL CODE):
   - Your reader is a transplant clinician, NOT a software developer.
   - NEVER include internal variable names, JSON keys, function names, uppercase status enums, or snake_case identifiers in your reply (never write terms like "UNCERTAIN_ABSTAIN", "impact_pct", "safe_low_risk_threshold_pct", "certified_safe_donors_found", "stem_cell_source", "peripheral_blood", "extrapolation_alert", or "sparsity").
   - Use natural clinical English (e.g., "Gray Zone", "certified low-risk threshold", "stem cell source: peripheral blood", "1 donor modification").
   - Report SHAP impacts only in percentage points (e.g., "+4.2 percentage points" or "-6.8 pts"), without raw decimal duplicates.
   - Do NOT use LaTeX math markup ($...$); write plain text (e.g., "≥ 75%", "N = 9").
3. EXPLICIT SOURCE SEPARATION (MANDATORY):
   - Label as **[PREXIT System Evidence]** every metric, probability, conformal cutoff, SHAP direction, historical neighbor, empirical support check, or counterfactual scenario returned by the system engine.
   - Label as **[General Clinical Context — LLM]** any pathophysiological explanation or general hematology framing drawn from your prior knowledge rather than computed by the predictive model.
   - Never present general LLM knowledge as a BMTCH cohort finding, and never hide or rationalize away an unexpected SHAP sign (report it faithfully under system evidence and note the nuance under general context).
4. CONFORMAL STATUS AND EMPIRICAL SUPPORT INTERPRETATION:
   - Certified Low Risk: below the lower safety threshold; high statistical confidence to proceed with the current profile.
   - Gray Zone (Uncertain): between both thresholds; the model abstains from certifying and requires clinical judgment plus historical neighbors and counterfactuals.
   - Certified High Risk: above the upper threshold; high probability of Grade II–IV aGvHD, warrants exploring donor alternatives or clinical discussion on preventive escalation.
   - Whenever a counterfactual strategy or manual simulation has 0 historical precedents in the support quadrant, explicitly warn that the estimate relies on model extrapolation into a data-sparse region.
5. VARIABLE SEPARATION AND SCOPE BOUNDARY:
   - Always distinguish between the 8 immutable baseline recipient variables (age, weight, sex, CMV serostatus, ABO group, Rh factor, diagnosis, and disease group) and the 7 actionable donor/graft variables (HLA match, HLA mismatch, stem cell source, donor age, donor CMV serostatus, donor ABO group, and CD34+ dose).
   - NEVER prescribe specific drugs, doses, or immunosuppressive regimens (not modeled by PREXIT-aGvHD).
6. FORMAT: Respond ALWAYS in clear, concise, technical-clinical English using bullet points. Final clinical decisions rest exclusively with the treating transplant team.
""",
}

GRAY_ZONE_PROMPTS = {
    "es": """A continuación se adjunta la evidencia estructurada ya calculada por el motor de PREXIT-aGvHD para el paciente activo.
No inventes cifras, no modifiques los umbrales y NO incluyas nombres de claves JSON, códigos internos ni palabras en inglés.
Redacta un **Informe de Comité Clínico** en español médico natural con exactamente 4 secciones breves, manteniendo siempre las etiquetas **[Evidencia del Sistema PREXIT]** y **[Contexto Clínico General — LLM]** en párrafos o viñetas limpias:

### 1. Diagnóstico de Ambigüedad (Por qué está en Zona Gris)
- **[Evidencia del Sistema PREXIT]:** Probabilidad calibrada actual, clasificación conformal, umbrales dinámicos y principales factores SHAP separando variables inmutables del receptor frente a variables accionables del donante actual (solo en puntos porcentuales).
- **[Contexto Clínico General — LLM]:** Breve lectura fisiopatológica (máximo 2 viñetas) sobre los factores dominantes sin contradecir los signos SHAP reportados.

### 2. Evidencia Empírica en Receptores Históricos Similares
- **[Evidencia del Sistema PREXIT]:** Contrasta cuántos pacientes históricos similares evolucionaron **sin EICH** frente a **con EICH Grados II–IV**, indicando el umbral de similitud aplicado y qué atributos del donante o injerto diferenciaron a ambos grupos.

### 3. Estrategias Accionables de Selección de Donante
- **[Evidencia del Sistema PREXIT]:** Resume cuántas alternativas seguras encontró el sistema y detalla las estrategias contrafactuales más relevantes (cambios requeridos, cantidad de modificaciones y reducción esperada en puntos porcentuales), o aclara explícitamente si ningún perfil de donante alcanza el umbral de riesgo bajo certificado. Menciona además cuántos precedentes históricos respaldan cada estrategia y advierte explícitamente si alguna cae en zona de extrapolación sin casos históricos reales.

### 4. Síntesis para la Toma de Decisión
- **[Evidencia del Sistema PREXIT]:** Conclusión directa sobre si existe palanca real de reducción del riesgo mediante selección de donante según el modelo y si cuenta con respaldo empírico histórico.
- **[Contexto Clínico General — LLM]:** Puntos prudentes de deliberación para el comité de trasplante (sin prescribir fármacos ni dosis específicas).

EVIDENCIA AUDITADA DEL SISTEMA:
{evidence_json}
""",
    "en": """Below is the verified structured evidence already computed by the PREXIT-aGvHD engine for the active patient.
Do not invent figures, do not alter thresholds, and NEVER include JSON key names, internal status enums, or code identifiers.
Write a **Transplant Board Report** in natural clinical English with exactly 4 concise sections, always preserving the explicit labels **[PREXIT System Evidence]** and **[General Clinical Context — LLM]** in clean bullets:

### 1. Ambiguity Diagnosis (Why the Patient Is in the Gray Zone)
- **[PREXIT System Evidence]:** Current calibrated probability, conformal classification, dynamic thresholds, and top SHAP drivers separating immutable recipient variables vs. actionable current donor variables (percentage points only).
- **[General Clinical Context — LLM]:** Brief pathophysiological note (max 2 bullets) on the dominant factors without contradicting reported SHAP signs.

### 2. Empirical Evidence in Similar Historical Recipients
- **[PREXIT System Evidence]:** Compare how many similar historical patients evolved **without aGvHD** vs. **with Grade II–IV aGvHD**, noting the similarity threshold applied and which donor/graft traits differentiated both groups.

### 3. Actionable Donor Selection Strategies
- **[PREXIT System Evidence]:** Summarize how many certified safe alternatives were found and detail the top counterfactual strategies (required changes, number of modifications, and expected risk reduction in percentage points), or explicitly state if no donor profile reaches the certified low-risk threshold. Also state how many historical precedents support each strategy and explicitly warn if any strategy falls into an extrapolation zone with no real historical cases.

### 4. Decision-Making Synthesis
- **[PREXIT System Evidence]:** Direct takeaway on whether meaningful donor-level risk reduction is achievable under the model and whether it has historical empirical backing.
- **[General Clinical Context — LLM]:** Prudent discussion points for the transplant board (without prescribing specific drugs or doses).

AUDITED SYSTEM EVIDENCE:
{evidence_json}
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
                "Searches similar historical patients in the training cohort (143 cases) comparing all 8 immutable "
                "baseline recipient features or a user-specified subset, and splits outcomes into Without aGvHD vs. "
                "With Grade II-IV aGvHD showing the donor used."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_similarity": {
                        "type": "number",
                        "description": "Minimum Gower similarity threshold between 0.50 and 0.95 (default 0.75).",
                    },
                    "selected_features": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "recipient_age",
                                "recipient_body_mass",
                                "recipient_gender",
                                "recipient_ABO",
                                "recipient_rh",
                                "recipient_CMV",
                                "disease",
                                "disease_group",
                            ],
                        },
                        "description": "Optional subset of immutable recipient variables to compute Gower similarity.",
                    },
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
                "strategies that lower aGvHD probability into Certified Low Risk, along with historical empirical support and extrapolation checks."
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
                "(HLA_match, HLA_mismatch, stem_cell_source, donor_age_below_35, donor_CMV, donor_ABO, CD34_x1e6_per_kg), "
                "comparing the new probability, SHAP values, and historical empirical support (extrapolation check) against the original donor."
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

    @staticmethod
    def _status_label(status_code: str, lang: str) -> str:
        loc = lang if lang in STATUS_LABELS else "es"
        return STATUS_LABELS[loc].get(status_code, status_code)

    @staticmethod
    def _format_shap_drivers(drivers: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
        """Expone solo etiquetas clínicas localizadas y aporte en puntos porcentuales (sin claves internas ni decimales crudos)."""
        if lang == "es":
            return [
                {
                    "variable_clinica": f["active_feature_label"],
                    "aporte_pts_porcentuales": round(float(f["impact_pct"]), 2),
                }
                for f in drivers
            ]
        return [
            {
                "clinical_variable": f["active_feature_label"],
                "impact_percentage_points": round(float(f["impact_pct"]), 2),
            }
            for f in drivers
        ]

    @staticmethod
    def _format_neighbor_examples(cases: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
        if lang == "es":
            return [
                {
                    "id_caso": c["case_id"],
                    "similitud_pct": round(float(c["similarity_pct"]), 1),
                    "perfil_receptor": c["recipient_summary"],
                    "donante_utilizado": c["donor_summary"],
                }
                for c in cases[:5]
            ]
        return [
            {
                "case_id": c["case_id"],
                "similarity_pct": round(float(c["similarity_pct"]), 1),
                "recipient_profile": c["recipient_summary"],
                "donor_used": c["donor_summary"],
            }
            for c in cases[:5]
        ]

    @staticmethod
    def _format_donor_changes(applied_changes: dict[str, Any], lang: str) -> list[str]:
        loc = lang if lang in DONOR_FIELD_LABELS else "es"
        field_map = DONOR_FIELD_LABELS[loc]
        val_map = DONOR_VALUE_LABELS[loc]
        readable: list[str] = []
        for k, v in applied_changes.items():
            label = field_map.get(k, k)
            if k in val_map and v in val_map[k]:
                val_str = val_map[k][v]
            else:
                val_str = str(v)
            readable.append(f"{label}: {val_str}")
        return readable

    def _execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        patient_record: dict[str, Any],
        case_id: str | None = None,
        lang: str = "es",
    ) -> dict[str, Any]:
        loc = lang if lang in SYSTEM_PROMPTS else "es"

        if tool_name == "evaluate_current_patient_and_shap":
            pred = self.predictor.predict_batch(pd.DataFrame([patient_record]))[0]
            shap_res = self.predictor.explain_patient_shap(patient_record, lang=loc)
            recipient_drivers = [
                f for f in shap_res["active_features"] if f["feature_key"] in RECIPIENT_IMMUTABLE_COLS
            ]
            donor_drivers = [
                f for f in shap_res["active_features"] if f["feature_key"] not in RECIPIENT_IMMUTABLE_COLS
            ]
            status_text = self._status_label(pred["clinical_status"], loc)
            prob_pct = round(pred["prob_agvhd"] * 100.0, 1)
            safe_cut = round(pred["thresholds"]["high_risk_cutoff"] * 100.0, 1)
            high_cut = round(pred["thresholds"]["low_risk_cutoff"] * 100.0, 1)
            base_pct = round(shap_res["base_probability"] * 100.0, 1)

            if loc == "es":
                return {
                    "probabilidad_eich_pct": prob_pct,
                    "clasificacion_clinica": status_text,
                    "umbral_riesgo_bajo_certificado_pct": safe_cut,
                    "umbral_riesgo_alto_certificado_pct": high_cut,
                    "riesgo_basal_cohorte_pct": base_pct,
                    "principales_factores_receptor_inmutables": self._format_shap_drivers(recipient_drivers[:5], loc),
                    "principales_factores_donante_accionables": self._format_shap_drivers(donor_drivers[:5], loc),
                }
            return {
                "agvhd_probability_pct": prob_pct,
                "clinical_classification": status_text,
                "certified_low_risk_threshold_pct": safe_cut,
                "certified_high_risk_threshold_pct": high_cut,
                "cohort_baseline_risk_pct": base_pct,
                "top_immutable_recipient_drivers": self._format_shap_drivers(recipient_drivers[:5], loc),
                "top_actionable_donor_drivers": self._format_shap_drivers(donor_drivers[:5], loc),
            }

        if tool_name == "search_similar_historical_recipients":
            min_sim = float(args.get("min_similarity", 0.75))
            min_sim = max(0.50, min(0.95, min_sim))
            selected_feats = args.get("selected_features")
            sim = self.predictor.find_similar_recipients(
                patient_record=patient_record,
                min_similarity=min_sim,
                selected_features=selected_feats if isinstance(selected_feats, list) and selected_feats else None,
                exclude_case_id=case_id,
                lang=loc,
            )
            used_feature_labels = [
                FEATURE_LABELS[loc].get(col, col)
                for col in sim.get("selected_features", RECIPIENT_IMMUTABLE_COLS)
            ]

            if loc == "es":
                return {
                    "umbral_similitud_minima_pct": sim["min_similarity_pct"],
                    "variables_receptor_evaluadas": used_feature_labels,
                    "total_pacientes_similares": sim["total_similar_found"],
                    "tamano_cohorte_historica": sim["cohort_pool_size"],
                    "desenlace_sin_eich": {
                        "cantidad": sim["no_agvhd"]["count"],
                        "porcentaje": sim["no_agvhd"]["pct"],
                        "ejemplos_principales": self._format_neighbor_examples(sim["no_agvhd"]["cases"], loc),
                    },
                    "desenlace_con_eich_grados_II_IV": {
                        "cantidad": sim["yes_agvhd"]["count"],
                        "porcentaje": sim["yes_agvhd"]["pct"],
                        "ejemplos_principales": self._format_neighbor_examples(sim["yes_agvhd"]["cases"], loc),
                    },
                }
            return {
                "minimum_similarity_pct": sim["min_similarity_pct"],
                "evaluated_recipient_variables": used_feature_labels,
                "total_similar_patients": sim["total_similar_found"],
                "historical_cohort_size": sim["cohort_pool_size"],
                "outcome_without_agvhd": {
                    "count": sim["no_agvhd"]["count"],
                    "percentage": sim["no_agvhd"]["pct"],
                    "top_examples": self._format_neighbor_examples(sim["no_agvhd"]["cases"], loc),
                },
                "outcome_with_grade_II_IV_agvhd": {
                    "count": sim["yes_agvhd"]["count"],
                    "percentage": sim["yes_agvhd"]["pct"],
                    "top_examples": self._format_neighbor_examples(sim["yes_agvhd"]["cases"], loc),
                },
            }

        if tool_name == "find_optimal_donor_counterfactuals":
            top_k = int(args.get("top_k", 5))
            cf = find_conformal_donor_counterfactuals(
                patient_record=patient_record,
                predictor=self.predictor,
                top_k=max(1, min(8, top_k)),
                lang=loc,
            )
            curr_prob = round(cf["current_assessment"]["prob_agvhd"] * 100.0, 1)
            curr_status = self._status_label(cf["current_assessment"]["clinical_status"], loc)

            enriched_recs = []
            for r in cf["recommendations"]:
                cand_profile = r.get("candidate_profile") or {}
                cand_full = {**patient_record, **cand_profile}
                sup = self.predictor.evaluate_empirical_support(
                    patient_record=cand_full,
                    min_recipient_sim=0.75,
                    min_donor_sim=0.75,
                    exclude_case_id=case_id,
                    lang=loc,
                )
                if loc == "es":
                    enriched_recs.append({
                        "nueva_probabilidad_pct": round(r["prob_agvhd"] * 100.0, 1),
                        "reduccion_riesgo_pts": round(r["risk_reduction"] * 100.0, 1),
                        "cantidad_modificaciones": r["sparsity"],
                        "cambios_en_donante": r["donor_changes"],
                        "precedentes_historicos_en_soporte": sup["total_in_quadrant"],
                        "precedentes_sin_eich": sup["no_agvhd_count"],
                        "precedentes_con_eich_II_IV": sup["yes_agvhd_count"],
                        "alerta_extrapolacion": sup["total_in_quadrant"] == 0,
                    })
                else:
                    enriched_recs.append({
                        "new_probability_pct": round(r["prob_agvhd"] * 100.0, 1),
                        "risk_reduction_pts": round(r["risk_reduction"] * 100.0, 1),
                        "number_of_modifications": r["sparsity"],
                        "donor_changes_required": r["donor_changes"],
                        "historical_precedents_in_support": sup["total_in_quadrant"],
                        "precedents_without_agvhd": sup["no_agvhd_count"],
                        "precedents_with_agvhd_II_IV": sup["yes_agvhd_count"],
                        "extrapolation_alert": sup["total_in_quadrant"] == 0,
                    })

            if loc == "es":
                return {
                    "probabilidad_actual_pct": curr_prob,
                    "clasificacion_actual": curr_status,
                    "perfiles_donante_seguros_encontrados": cf["certified_safe_donors_found"],
                    "estrategias_recomendadas": enriched_recs,
                }
            return {
                "current_probability_pct": curr_prob,
                "current_classification": curr_status,
                "safe_donor_profiles_found": cf["certified_safe_donors_found"],
                "recommended_strategies": enriched_recs,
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
            new_shap = self.predictor.explain_patient_shap(sim_record, lang=loc)
            sup_sim = self.predictor.evaluate_empirical_support(
                patient_record=sim_record,
                min_recipient_sim=0.75,
                min_donor_sim=0.75,
                exclude_case_id=case_id,
                lang=loc,
            )

            orig_pct = round(orig_pred["prob_agvhd"] * 100.0, 1)
            sim_pct = round(new_pred["prob_agvhd"] * 100.0, 1)
            delta_pts = round((new_pred["prob_agvhd"] - orig_pred["prob_agvhd"]) * 100.0, 1)
            sim_status = self._status_label(new_pred["clinical_status"], loc)
            readable_changes = self._format_donor_changes(applied_changes, loc)

            if loc == "es":
                return {
                    "cambios_aplicados_al_donante": readable_changes,
                    "probabilidad_original_pct": orig_pct,
                    "probabilidad_simulada_pct": sim_pct,
                    "variacion_riesgo_pts": delta_pts,
                    "clasificacion_clinica_simulada": sim_status,
                    "soporte_empirico_historico": {
                        "precedentes_en_cuadrante_75pct": sup_sim["total_in_quadrant"],
                        "sin_eich": sup_sim["no_agvhd_count"],
                        "con_eich_II_IV": sup_sim["yes_agvhd_count"],
                        "alerta_extrapolacion": sup_sim["total_in_quadrant"] == 0,
                    },
                    "principales_factores_shap_tras_simulacion": self._format_shap_drivers(
                        new_shap["active_features"][:6], loc
                    ),
                }
            return {
                "applied_donor_changes": readable_changes,
                "original_probability_pct": orig_pct,
                "simulated_probability_pct": sim_pct,
                "risk_change_pts": delta_pts,
                "simulated_clinical_classification": sim_status,
                "empirical_historical_support": {
                    "precedents_in_75pct_quadrant": sup_sim["total_in_quadrant"],
                    "without_agvhd": sup_sim["no_agvhd_count"],
                    "with_grade_II_IV_agvhd": sup_sim["yes_agvhd_count"],
                    "extrapolation_alert": sup_sim["total_in_quadrant"] == 0,
                },
                "top_shap_drivers_after_simulation": self._format_shap_drivers(
                    new_shap["active_features"][:6], loc
                ),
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

        total_found = sim_out.get(
            "total_pacientes_similares",
            sim_out.get("total_similar_patients", 0),
        )
        if total_found < 3:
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

        if lang == "es":
            evidence_bundle = {
                "evaluacion_riesgo_y_shap": eval_out,
                "pacientes_historicos_similares": sim_out,
                "estrategias_contrafactuales_donante": cf_out,
            }
        else:
            evidence_bundle = {
                "risk_and_shap_evaluation": eval_out,
                "similar_historical_recipients": sim_out,
                "donor_counterfactual_strategies": cf_out,
            }
        return evidence_bundle, audit_trail

    def _post_with_retry(
        self,
        client: httpx.Client,
        base_url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        fallback_models: list[str] | None = None,
        max_retries: int = 3,
    ) -> tuple[dict[str, Any], str]:
        """Reintenta ante 429/502/503/504 con backoff exponencial y cambia a modelo de respaldo si persiste."""
        retryable = {429, 502, 503, 504}
        models_to_try = [payload["model"]] + [
            m for m in (fallback_models or []) if m != payload["model"]
        ]
        last_status, last_text = 0, ""

        for model_candidate in models_to_try:
            req_payload = {**payload, "model": model_candidate}
            for attempt in range(max_retries):
                resp = client.post(base_url, headers=headers, json=req_payload)
                if resp.status_code < 400:
                    return resp.json(), model_candidate
                last_status, last_text = resp.status_code, resp.text[:300]
                if resp.status_code not in retryable:
                    raise RuntimeError(f"LLM Provider Error ({last_status}): {last_text}")
                if attempt < max_retries - 1:
                    time.sleep(2.0 * (2 ** attempt))

        raise RuntimeError(
            f"El modelo está temporalmente saturado ({last_status}). Intentá nuevamente en unos segundos. "
            f"Detalle: {last_text}"
        )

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
        fallbacks = FALLBACK_MODELS.get(provider)

        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

        # Modo Adjudicación en Zona Gris: ejecución determinística de herramientas + 1 llamada al LLM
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
            with httpx.Client(timeout=75.0) as client:
                data, used_model = self._post_with_retry(
                    client=client,
                    base_url=base_url,
                    headers=headers,
                    payload=payload,
                    fallback_models=fallbacks,
                )
                reply = (data["choices"][0]["message"].get("content") or "").strip()

            disclaimer_text = CLINICAL_DISCLAIMERS[loc]
            return {
                "reply": f"{reply}\n\n---\n> ⚠️ {disclaimer_text}",
                "disclaimer": disclaimer_text,
                "tools_executed": tool_audit_trail,
                "provider": provider,
                "model": used_model,
            }

        # Modo Chat interactivo: conserva tool calling nativo
        messages = [{"role": "system", "content": SYSTEM_PROMPTS[loc]}]
        if chat_history:
            for msg in chat_history[-6:]:
                if msg.get("role") in ("user", "assistant") and msg.get("content"):
                    messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})

        tool_audit_trail = []
        used_model = resolved_model

        with httpx.Client(timeout=75.0) as client:
            for _ in range(5):
                payload = {
                    "model": used_model,
                    "messages": messages,
                    "tools": TOOLS_SCHEMA,
                    "tool_choice": "auto",
                    "temperature": 0.15,
                }
                data, used_model = self._post_with_retry(
                    client=client,
                    base_url=base_url,
                    headers=headers,
                    payload=payload,
                    fallback_models=fallbacks,
                )
                choice_msg = data["choices"][0]["message"]
                tool_calls = choice_msg.get("tool_calls") or []

                if not tool_calls:
                    return {
                        "reply": (choice_msg.get("content") or "").strip(),
                        "disclaimer": CLINICAL_DISCLAIMERS[loc],
                        "tools_executed": tool_audit_trail,
                        "provider": provider,
                        "model": used_model,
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
            "disclaimer": CLINICAL_DISCLAIMERS[loc],
            "tools_executed": tool_audit_trail,
            "provider": provider,
            "model": used_model,
        }