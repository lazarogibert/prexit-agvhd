import json
import os
from pathlib import Path
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="PREXIT-aGvHD | Pre-transplant Risk & Intervention Tuning",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# DICCIONARIO BILINGÜE (ESPAÑOL / INGLÉS)
# ==============================================================================
I18N = {
    "es": {
        "lang_label": "🌐 Idioma / Language",
        "brand_sub": "Pre-transplant Risk, Explainability & Intervention Tuning",
        "sidebar_case_header": "### 📋 Caso Clínico Activo",
        "sidebar_case_select": "Paciente de prueba:",
        "custom_case_opt": "Entrada manual personalizada",
        "gt_pos": "<b>Desenlace real:</b> Desarrolló EICH (II–IV)",
        "gt_neg": "<b>Desenlace real:</b> Sin EICH (II–IV)",
        "top_k_slider": "Estrategias de donante a evaluar",
        "llm_expander": "🤖 Configuración Agente LLM (Open-Source / Gratis)",
        "llm_provider": "Proveedor / Modelo",
        "llm_api_key": "API Key (opcional si ya está en entorno)",
        "llm_hint_gemma": "Simula pesos abiertos Apache 2.0 (Gemma 4) vía API. Para uso con PHI real, desplegar en servidor local hospitalario.",
        "llm_hint_local": "Conecta a Ollama/vLLM en red local (`http://127.0.0.1:11434/v1` o `LLM_BASE_URL`) sin salida de datos externos ni API Key.",
        "audit_expander": "🔍 Auditoría Técnica del Modelo",
        "audit_body": (
            "- **Arquitectura:** Transfer Learning Multi-Entrada con restricción de monotonicidad clínica (`ONNX`).\n"
            "- **Calibración:** Platt/Logit monótona (Brier en test: `0.2198`, prevalencia cohorte BMTCH: `~60%`) + Mondrian Cross-Conformal asimétrico ($\\alpha_1 = 0.05$, $\\alpha_0 = 0.10$).\n"
            "- **Explicabilidad y Agente:** Valores SHAP exactos sobre 15 variables y separación explícita entre evidencia del sistema y contexto general del LLM."
        ),
        "main_title": "### PREXIT-aGvHD · Evaluación Pre-Trasplante de Riesgo de EICH Agudo (Grados II–IV)",
        "main_sub": "Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD · Estratificación conformal y selección óptima de donante",
        "tab_1": "📊 1. Riesgo, Explicabilidad y Casos Vecinos",
        "tab_2": "🧬 2. Selección de Donante y Simulador Manual",
        "tab_3": "🤖 3. Copiloto Clínico y Adjudicación Zona Gris",
        "patient_card_title": "**Datos Pre-Trasplante del Paciente (15 Variables Clínicas)**",
        "rec_caption": "PERFIL DEL RECEPTOR (8 VARIABLES INMUTABLES)",
        "don_caption": "PERFIL DEL DONANTE E INJERTO ACTUAL (7 VARIABLES ACCIONABLES)",
        "lbl_age": "Edad (años)",
        "lbl_weight": "Peso (kg)",
        "lbl_sex": "Sexo",
        "lbl_rec_cmv": "CMV Receptor",
        "lbl_disease": "Diagnóstico",
        "lbl_disease_grp": "Grupo Diag.",
        "lbl_rec_abo": "ABO Receptor",
        "lbl_rec_rh": "Rh Receptor",
        "lbl_hla_match": "Compat. HLA",
        "lbl_hla_mismatch": "Disparidad HLA",
        "lbl_source": "Fuente Células",
        "lbl_donor_age": "Donante <35a",
        "lbl_donor_cmv": "CMV Donante",
        "lbl_donor_abo": "ABO Donante",
        "lbl_cd34": "Dosis CD34+ (10⁶/kg)",
        "api_err": "No se pudo conectar con la API en {url}. Verificá que FastAPI esté corriendo (`uvicorn api.main:app --host 127.0.0.1 --port 8000`). Detalle: {exc}",
        "risk_card_title": "**Riesgo Estimado de EICH Agudo (Grados II–IV)**",
        "vs_cohort": "<b>{delta:+.1f} pts</b> respecto a la media de la cohorte ({base:.1f}%)",
        "zone_low": "Bajo Riesgo",
        "zone_gray": "Zona Gris",
        "zone_high": "Alto Riesgo",
        "cohort_annot": "Cohorte: {pct:.1f}%",
        "patient_annot": "<b>Paciente: {pct:.1f}%</b>",
        "legend_low": "🟢 <b>Bajo:</b> &lt; {cut:.1f}%",
        "legend_gray": "🟡 <b>Zona Gris:</b> {low:.1f}%–{high:.1f}%",
        "legend_high": "🔴 <b>Alto:</b> &gt; {cut:.1f}%",
        "uncertain_info": (
            "**Criterio de incertidumbre:** El paciente cae en la banda intermedia donde los perfiles con y sin EICH se solapan. "
            "Inspeccione los casos históricos similares abajo o ejecute el Agente de Adjudicación en la Pestaña 3."
        ),
        "shap_title": "Explicabilidad Local SHAP (15 Variables Activas)",
        "shap_sub": "Base: {base:.1f}% → Paciente: {pred:.1f}% (Rojo: aumenta riesgo | Azul: reduce riesgo)",
        "shap_xaxis": "Aporte a la probabilidad de EICH (puntos porcentuales)",
        "shap_hover": "<b>%{y}</b><br>Impacto en P(EICH): %{x:+.2f} pts<extra></extra>",
        "sim_title": "**Similitud de Pacientes Históricos (Cohorte de Entrenamiento · Perfil del Receptor)**",
        "sim_caption": "Compara las 8 variables basales inmutables del receptor contra la cohorte histórica de entrenamiento y muestra ambos desenlaces reales.",
        "sim_slider": "Umbral mínimo de similitud clínica (%)",
        "sim_err": "No se pudo consultar similitud histórica: {exc}",
        "sim_empty": "No se encontraron pacientes históricos con similitud ≥ **{min_sim}%** (sobre {pool} casos de entrenamiento). Reducí el umbral para ampliar la búsqueda.",
        "sim_found": "Se encontraron **{total} pacientes históricos** con similitud ≥ **{min_sim}%** respecto al receptor actual:",
        "out_no_title": "🟢 Desenlace Sin EICH (Negativos): {count} pacientes ({pct:.0f}%)",
        "out_yes_title": "🔴 Desenlace Con EICH II–IV (Positivos): {count} pacientes ({pct:.0f}%)",
        "out_no_empty": "Ningún caso sin EICH supera este umbral de similitud.",
        "out_yes_empty": "Ningún caso con EICH supera este umbral de similitud.",
        "out_no_more": "+ {extra} pacientes adicionales sin EICH",
        "out_yes_more": "+ {extra} pacientes adicionales con EICH II–IV",
        "sim_tag": "sim.",
        "rec_lbl": "Receptor",
        "don_lbl": "Donante usado",
        "sim_feats_label": "Variables del receptor incluidas en la similitud (Gower):",
        "sim_feats_empty_warn": "Seleccioná al menos 1 variable del receptor para calcular la similitud clínica.",
        "sim_feats_few_note": "Con menos de 3 variables seleccionadas, la similitud de Gower toma valores discretos amplios; considerá agregar otro criterio clínico para mayor especificidad.",
        "sim_feats_active_tag": "Calculado sobre {n}/8 variables del receptor.",
        "rec_feat_labels": {
            "disease": "Diagnóstico",
            "disease_group": "Grupo diagnóstico",
            "recipient_age": "Edad",
            "recipient_body_mass": "Peso",
            "recipient_gender": "Sexo",
            "recipient_CMV": "CMV receptor",
            "recipient_ABO": "ABO receptor",
            "recipient_rh": "Rh receptor",
        },
        "emp_title": "**C. Auditoría de Soporte Empírico (Receptor Actual vs. Donante Simulado)**",
        "emp_cap": "Verifica si la combinación actual del simulador tiene precedentes reales en la cohorte histórica (143 casos) o si el modelo está extrapolando en una región sin datos.",
        "emp_rec_slider": "Umbral similitud receptor (%)",
        "emp_don_slider": "Umbral similitud donante (%)",
        "emp_sync_toggle": "Usar las variables de receptor elegidas en Pestaña 1",
        "emp_err": "No se pudo evaluar el soporte empírico histórico: {exc}",
        "emp_xaxis": "Similitud del Receptor (%)",
        "emp_yaxis": "Similitud del Donante Simulado (%)",
        "emp_quad_annot": "Zona de soporte ({n} casos)",
        "emp_leg_no_in": "Sin EICH (en soporte)",
        "emp_leg_yes_in": "Con EICH II–IV (en soporte)",
        "emp_leg_no_out": "Sin EICH (fuera de umbral)",
        "emp_leg_yes_out": "Con EICH II–IV (fuera de umbral)",
        "emp_alert_none": (
            "**Alerta de extrapolación (0 precedentes históricos):** Ningún caso en la cohorte combina simultáneamente "
            "similitud de receptor ≥ {r_cut:.0f}% y similitud de donante ≥ {d_cut:.0f}%. Interprete la probabilidad simulada con cautela."
        ),
        "emp_alert_low": (
            "**Soporte empírico limitado ({n} precedente/s):** Solo {n} caso/s cumplen ambos umbrales "
            "({n_no} sin EICH, {n_yes} con EICH II–IV). La estimación tiene respaldo escaso en la cohorte histórica."
        ),
        "emp_alert_ok": (
            "**Soporte empírico verificado ({n} precedentes):** {n_no} sin EICH ({pct_no:.0f}%) frente a "
            "{n_yes} con EICH II–IV ({pct_yes:.0f}%) cumplen ambos umbrales (receptor ≥ {r_cut:.0f}% y donante ≥ {d_cut:.0f}%)."
        ),
        "emp_closest_lbl": "**Caso histórico más cercano disponible:** {cid} ({r_sim:.1f}% receptor · {d_sim:.1f}% donante · {out})",
        "emp_out_no": "Sin EICH",
        "emp_out_yes": "Con EICH II–IV",
        "emp_list_title": "**Precedentes en el cuadrante de soporte**",
        "emp_list_empty": "Sin casos dentro del cuadrante actual. Reducí alguno de los umbrales para explorar casos cercanos.",
        "cf_title": "**A. Estrategias Contrafactuales Automáticas (Selección Óptima de Donante)** — Riesgo con donante actual: **{prob:.1f}%**",
        "cf_already_safe": "El donante actual ya alcanza **Riesgo Bajo Certificado ({prob:.1f}% < {cut:.1f}%)**. No se requieren cambios obligatorios, aunque puede simular modificaciones manualmente abajo.",
        "cf_none": "Se evaluaron {n} combinaciones de donante y ninguna logra reducir el riesgo por debajo del umbral certificado ({cut:.1f}%). Explore reducciones parciales de riesgo en el simulador manual de abajo.",
        "cf_found": "Se encontraron **{n} perfiles de donante** que desplazan la probabilidad hacia la zona de **Riesgo Bajo Certificado (< {cut:.1f}%)**:",
        "db_thresh": "<b>Umbral Riesgo Bajo: {cut:.1f}%</b>",
        "db_strat": "<b>Estrategia #{rank}</b> ({n} cambio/s)",
        "db_orig": "Donante Original",
        "db_rec": "Donante Recomendado",
        "db_xaxis": "Probabilidad estimada de EICH Agudo (%)",
        "strat_row": "**Estrategia #{idx}** · {changes}",
        "btn_load_sim": "Cargar en simulador",
        "sim_man_title": "**B. Simulador Manual del Especialista (Tiempo Real)**",
        "sim_man_cap": "Modifique los parámetros del donante o injerto para observar al instante el impacto sobre P(EICH) y los valores SHAP.",
        "btn_restore": "🔄 Restaurar donante original",
        "sim_man_sub": "PARÁMETROS ACCIONABLES DEL DONANTE E INJERTO",
        "sim_man_impact_hdr": "IMPACTO CLÍNICO DE LA DECISIÓN MANUAL",
        "comp_shap_title": "Impacto SHAP Comparativo: Original vs. Decisión Manual",
        "comp_shap_sub": "★ atributos modificados | Riesgo Original: {orig:.1f}% → Manual: {man:.1f}%",
        "comp_was": "antes:",
        "agent_disclaimer_title": "⚠️ Aviso Clínico y Limitaciones del Asistente LLM",
        "agent_disclaimer_body": (
            "Las respuestas generadas por el Agente de Adjudicación y el Copiloto Conversacional utilizan un modelo de lenguaje (LLM) "
            "que <b>puede cometer errores, omitir matices o malinterpretar contexto clínico</b>. Esta herramienta es estrictamente un soporte "
            "informativo y <b>no constituye indicación médica</b>: toda decisión terapéutica o de selección de donante debe ser tomada exclusivamente "
            "por un especialista en trasplante basándose en su conocimiento, criterio clínico y la historia completa del paciente."
        ),
        "gz_title": "**⚖️ Agente de Adjudicación Clínica en Zona Gris**",
        "gz_cap_uncertain": "El paciente **{cid}** se encuentra en **Zona Gris ({prob:.1f}%)**. Este agente cruza automáticamente sus valores SHAP, los receptores históricos similares y los contrafactuales de donante para emitir un informe de comité.",
        "gz_cap_other": "El paciente **{cid}** tiene clasificación **{status}** ({prob:.1f}%). También podés ejecutar el informe integral de evidencia cruzada bajo demanda.",
        "btn_gz": "⚖️ Generar Dictamen de Adjudicación",
        "gz_spinner": "Ejecutando auditoría SHAP, casos históricos vecinos y contrafactuales...",
        "tools_audit": "🔍 Auditoría de herramientas ejecutadas ({n} llamadas · {prov} / {mdl})",
        "chat_title": "**💬 Copiloto Conversacional Clínico (Conectado al Motor ONNX / SHAP)**",
        "chat_cap": "Consultá en lenguaje natural sobre los factores de riesgo del paciente, casos históricos o simulaciones hipotéticas de donante.",
        "btn_clear_chat": "🗑️ Limpiar conversación",
        "q1_btn": "¿Por qué tiene este riesgo según SHAP?",
        "q1_prompt": "Explica qué variables del receptor y del donante impulsan principalmente el riesgo de EICH en este paciente según sus valores SHAP.",
        "q2_btn": "¿Qué donante funcionó en casos similares?",
        "q2_prompt": "Busca pacientes históricos similares al receptor y compara qué características de donante tuvieron los que NO desarrollaron EICH frente a los que sí.",
        "q3_btn": "Simular médula ósea + donante < 35a",
        "q3_prompt": "Simula cómo cambia la probabilidad de EICH si seleccionamos médula ósea (bone_marrow) y un donante menor de 35 años (yes).",
        "chat_placeholder": "Escribí tu consulta clínica sobre este paciente o posibles donantes...",
        "chat_spinner": "Consultando herramientas clínicas...",
        "tools_used": "🔍 Herramientas consultadas ({n})",
        "status_pills": {
            "CERTIFIED_LOW_RISK": '<span class="pill-low">● Riesgo Bajo Certificado</span>',
            "CERTIFIED_HIGH_RISK": '<span class="pill-high">● Riesgo Alto Certificado</span>',
            "UNCERTAIN_ABSTAIN": '<span class="pill-gray">● Zona Gris (Incertidumbre)</span>',
            "OUT_OF_DISTRIBUTION": '<span class="pill-gray">● Perfil Atípico</span>',
        },
        "opts": {
            "gender": {"male": "Masculino", "female": "Femenino"},
            "cmv": {"present": "Positivo", "absent": "Negativo"},
            "disease": {
                "Leukemia": "Leucemia",
                "chronic": "Leucemia crónica",
                "lymphoma": "Linfoma",
                "nonmalignant": "No maligna",
            },
            "disease_group": {"malignant": "Maligno", "nonmalignant": "No maligno"},
            "rh": {"plus": "Positivo (+)", "minus": "Negativo (-)"},
            "mismatch": {"matched": "Compatible", "mismatched": "Incompatible"},
            "source": {"peripheral_blood": "Sangre periférica", "bone_marrow": "Médula ósea"},
            "yesno": {"yes": "Sí (<35a)", "no": "No (≥35a)"},
        },
    },
    "en": {
        "lang_label": "🌐 Language / Idioma",
        "brand_sub": "Pre-transplant Risk, Explainability & Intervention Tuning",
        "sidebar_case_header": "### 📋 Active Clinical Case",
        "sidebar_case_select": "Test cohort patient:",
        "custom_case_opt": "Custom manual entry",
        "gt_pos": "<b>Actual outcome:</b> Developed aGvHD (II–IV)",
        "gt_neg": "<b>Actual outcome:</b> No aGvHD (II–IV)",
        "top_k_slider": "Donor strategies to evaluate",
        "llm_expander": "🤖 LLM Agent Settings (Open-Source / Free)",
        "llm_provider": "Provider / Model",
        "llm_api_key": "API Key (optional if set in environment)",
        "llm_hint_gemma": "Simulates open-weight Apache 2.0 (Gemma 4) via API. For real PHI, deploy on a local hospital server.",
        "llm_hint_local": "Connects to local Ollama/vLLM (`http://127.0.0.1:11434/v1` or `LLM_BASE_URL`) with zero external data egress.",
        "audit_expander": "🔍 Model Technical Audit",
        "audit_body": (
            "- **Architecture:** Multi-Input Transfer Learning with clinical monotonicity constraints (`ONNX`).\n"
            "- **Calibration:** Monotonic Platt/Logit scaling (test Brier: `0.2198`, BMTCH cohort prevalence: `~60%`) + Asymmetric Mondrian Cross-Conformal ($\\alpha_1 = 0.05$, $\\alpha_0 = 0.10$).\n"
            "- **Explainability & Agent:** Exact local SHAP across 15 features with explicit separation between system evidence and general LLM context."
        ),
        "main_title": "### PREXIT-aGvHD · Pre-Transplant Acute GvHD (Grades II–IV) Risk Assessment",
        "main_sub": "Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD · Conformal stratification and optimal donor selection",
        "tab_1": "📊 1. Risk, Explainability & Similar Cases",
        "tab_2": "🧬 2. Donor Selection & Manual Simulator",
        "tab_3": "🤖 3. Clinical Copilot & Gray-Zone Adjudication",
        "patient_card_title": "**Pre-Transplant Patient Data (15 Clinical Features)**",
        "rec_caption": "RECIPIENT PROFILE (8 IMMUTABLE FEATURES)",
        "don_caption": "CURRENT DONOR & GRAFT PROFILE (7 ACTIONABLE FEATURES)",
        "lbl_age": "Age (yrs)",
        "lbl_weight": "Weight (kg)",
        "lbl_sex": "Sex",
        "lbl_rec_cmv": "Recipient CMV",
        "lbl_disease": "Diagnosis",
        "lbl_disease_grp": "Disease Group",
        "lbl_rec_abo": "Recipient ABO",
        "lbl_rec_rh": "Recipient Rh",
        "lbl_hla_match": "HLA Match",
        "lbl_hla_mismatch": "HLA Mismatch",
        "lbl_source": "Stem Cell Source",
        "lbl_donor_age": "Donor <35y",
        "lbl_donor_cmv": "Donor CMV",
        "lbl_donor_abo": "Donor ABO",
        "lbl_cd34": "CD34+ Dose (10⁶/kg)",
        "api_err": "Could not connect to the API at {url}. Verify FastAPI is running (`uvicorn api.main:app --host 127.0.0.1 --port 8000`). Detail: {exc}",
        "risk_card_title": "**Estimated Risk of Acute GvHD (Grades II–IV)**",
        "vs_cohort": "<b>{delta:+.1f} pts</b> vs. cohort baseline average ({base:.1f}%)",
        "zone_low": "Low Risk",
        "zone_gray": "Gray Zone",
        "zone_high": "High Risk",
        "cohort_annot": "Cohort: {pct:.1f}%",
        "patient_annot": "<b>Patient: {pct:.1f}%</b>",
        "legend_low": "🟢 <b>Low:</b> &lt; {cut:.1f}%",
        "legend_gray": "🟡 <b>Gray Zone:</b> {low:.1f}%–{high:.1f}%",
        "legend_high": "🔴 <b>High:</b> &gt; {cut:.1f}%",
        "uncertain_info": (
            "**Uncertainty criterion:** The patient falls within the intermediate band where aGvHD-positive and negative profiles overlap. "
            "Inspect similar historical cases below or run the Gray-Zone Adjudication Agent in Tab 3."
        ),
        "shap_title": "Local SHAP Explainability (15 Active Features)",
        "shap_sub": "Baseline: {base:.1f}% → Patient: {pred:.1f}% (Red: increases risk | Blue: decreases risk)",
        "shap_xaxis": "Contribution to aGvHD probability (percentage points)",
        "shap_hover": "<b>%{y}</b><br>Impact on P(aGvHD): %{x:+.2f} pts<extra></extra>",
        "sim_title": "**Historical Patient Similarity (Training Cohort · Recipient Profile)**",
        "sim_caption": "Compares the 8 immutable baseline recipient features against the historical training cohort and displays both actual outcomes.",
        "sim_slider": "Minimum clinical similarity threshold (%)",
        "sim_err": "Could not retrieve historical similarity: {exc}",
        "sim_empty": "No historical patients found with similarity ≥ **{min_sim}%** (out of {pool} training cases). Lower the threshold to broaden the search.",
        "sim_found": "Found **{total} historical patients** with similarity ≥ **{min_sim}%** to the current recipient:",
        "out_no_title": "🟢 Without aGvHD Outcome (Negatives): {count} patients ({pct:.0f}%)",
        "out_yes_title": "🔴 With Grade II–IV aGvHD Outcome (Positives): {count} patients ({pct:.0f}%)",
        "out_no_empty": "No aGvHD-free cases exceed this similarity threshold.",
        "out_yes_empty": "No aGvHD-positive cases exceed this similarity threshold.",
        "out_no_more": "+ {extra} additional patients without aGvHD",
        "out_yes_more": "+ {extra} additional patients with Grade II–IV aGvHD",
        "sim_tag": "sim.",
        "rec_lbl": "Recipient",
        "don_lbl": "Donor used",
        "sim_feats_label": "Recipient variables included in Gower similarity:",
        "sim_feats_empty_warn": "Select at least 1 recipient variable to compute clinical similarity.",
        "sim_feats_few_note": "Using fewer than 3 variables produces coarse/stepped Gower scores; consider adding another clinical criterion for higher specificity.",
        "sim_feats_active_tag": "Computed across {n}/8 recipient variables.",
        "rec_feat_labels": {
            "disease": "Diagnosis",
            "disease_group": "Disease group",
            "recipient_age": "Age",
            "recipient_body_mass": "Weight",
            "recipient_gender": "Sex",
            "recipient_CMV": "Recipient CMV",
            "recipient_ABO": "Recipient ABO",
            "recipient_rh": "Recipient Rh",
        },
        "emp_title": "**C. Empirical Support Audit (Current Recipient vs. Simulated Donor)**",
        "emp_cap": "Checks whether the simulated recipient–donor pair has real precedents in the historical cohort (143 cases) or whether the model is extrapolating into a data-sparse region.",
        "emp_rec_slider": "Recipient similarity threshold (%)",
        "emp_don_slider": "Donor similarity threshold (%)",
        "emp_sync_toggle": "Use recipient variables selected in Tab 1",
        "emp_err": "Could not evaluate historical empirical support: {exc}",
        "emp_xaxis": "Recipient Similarity (%)",
        "emp_yaxis": "Simulated Donor Similarity (%)",
        "emp_quad_annot": "Support zone ({n} cases)",
        "emp_leg_no_in": "No aGvHD (in support)",
        "emp_leg_yes_in": "aGvHD II–IV (in support)",
        "emp_leg_no_out": "No aGvHD (below threshold)",
        "emp_leg_yes_out": "aGvHD II–IV (below threshold)",
        "emp_alert_none": (
            "**Extrapolation alert (0 historical precedents):** No case in the cohort simultaneously meets "
            "recipient similarity ≥ {r_cut:.0f}% and donor similarity ≥ {d_cut:.0f}%. Interpret the simulated probability cautiously."
        ),
        "emp_alert_low": (
            "**Limited empirical support ({n} precedent/s):** Only {n} case/s meet both thresholds "
            "({n_no} without aGvHD, {n_yes} with aGvHD II–IV). Historical backing for this scenario is sparse."
        ),
        "emp_alert_ok": (
            "**Verified empirical support ({n} precedents):** {n_no} without aGvHD ({pct_no:.0f}%) vs. "
            "{n_yes} with aGvHD II–IV ({pct_yes:.0f}%) meet both thresholds (recipient ≥ {r_cut:.0f}% and donor ≥ {d_cut:.0f}%)."
        ),
        "emp_closest_lbl": "**Closest available historical case:** {cid} ({r_sim:.1f}% recipient · {d_sim:.1f}% donor · {out})",
        "emp_out_no": "No aGvHD",
        "emp_out_yes": "aGvHD II–IV",
        "emp_list_title": "**Precedents inside the support quadrant**",
        "emp_list_empty": "No cases inside the current quadrant. Lower either threshold to inspect nearby cases.",
        "cf_title": "**A. Automated Counterfactual Strategies (Optimal Donor Selection)** — Current donor risk: **{prob:.1f}%**",
        "cf_already_safe": "The current donor already achieves **Certified Low Risk ({prob:.1f}% < {cut:.1f}%)**. No mandatory changes are required, though you can simulate manual adjustments below.",
        "cf_none": "Evaluated {n} donor combinations and none reduces risk below the certified safe threshold ({cut:.1f}%). Explore partial risk reductions in the manual simulator below.",
        "cf_found": "Found **{n} donor profiles** that shift probability into the **Certified Low-Risk zone (< {cut:.1f}%)**:",
        "db_thresh": "<b>Low-Risk Threshold: {cut:.1f}%</b>",
        "db_strat": "<b>Strategy #{rank}</b> ({n} change/s)",
        "db_orig": "Original Donor",
        "db_rec": "Recommended Donor",
        "db_xaxis": "Estimated Acute GvHD Probability (%)",
        "strat_row": "**Strategy #{idx}** · {changes}",
        "btn_load_sim": "Load into simulator",
        "sim_man_title": "**B. Specialist Manual Simulator (Real-Time)**",
        "sim_man_cap": "Modify actionable donor or graft parameters to immediately observe the impact on P(aGvHD) and SHAP values.",
        "btn_restore": "🔄 Restore original donor",
        "sim_man_sub": "ACTIONABLE DONOR & GRAFT PARAMETERS",
        "sim_man_impact_hdr": "CLINICAL IMPACT OF MANUAL DECISION",
        "comp_shap_title": "Comparative SHAP Impact: Original vs. Manual Decision",
        "comp_shap_sub": "★ modified attributes | Original Risk: {orig:.1f}% → Manual: {man:.1f}%",
        "comp_was": "was:",
        "agent_disclaimer_title": "⚠️ Clinical Disclaimer & LLM Assistant Limitations",
        "agent_disclaimer_body": (
            "Outputs from the Adjudication Agent and Conversational Copilot rely on a Large Language Model (LLM) that "
            "<b>can make mistakes, miss nuances, or misinterpret clinical context</b>. This tool is strictly for informational decision support "
            "and <b>does not constitute medical advice</b>: every clinical and donor-selection decision must be made exclusively by a transplant "
            "specialist based on their medical expertise, clinical judgment, and the full patient record."
        ),
        "gz_title": "**⚖️ Gray-Zone Clinical Adjudication Agent**",
        "gz_cap_uncertain": "Patient **{cid}** is in the **Gray Zone ({prob:.1f}%)**. This agent automatically cross-references local SHAP values, similar historical recipients, and donor counterfactuals to generate a board report.",
        "gz_cap_other": "Patient **{cid}** is classified as **{status}** ({prob:.1f}%). You can also generate a full cross-evidence report on demand.",
        "btn_gz": "⚖️ Generate Adjudication Report",
        "gz_spinner": "Running SHAP audit, similar historical cases, and counterfactual search...",
        "tools_audit": "🔍 Executed tools audit trail ({n} calls · {prov} / {mdl})",
        "chat_title": "**💬 Conversational Clinical Copilot (Connected to ONNX / SHAP Engine)**",
        "chat_cap": "Ask in natural language about patient risk drivers, historical neighbor outcomes, or hypothetical donor simulations.",
        "btn_clear_chat": "🗑️ Clear chat",
        "q1_btn": "Why does this patient have this SHAP risk?",
        "q1_prompt": "Explain which recipient and donor variables primarily drive the aGvHD risk in this patient according to their SHAP values.",
        "q2_btn": "Which donor worked in similar cases?",
        "q2_prompt": "Search for historical patients similar to this recipient and compare which donor characteristics were used in those who did NOT develop aGvHD versus those who did.",
        "q3_btn": "Simulate bone marrow + donor < 35y",
        "q3_prompt": "Simulate how the aGvHD probability changes if we select bone marrow (bone_marrow) and a donor under 35 years old (yes).",
        "chat_placeholder": "Ask a clinical question about this patient or candidate donors...",
        "chat_spinner": "Querying clinical tools...",
        "tools_used": "🔍 Tools queried ({n})",
        "status_pills": {
            "CERTIFIED_LOW_RISK": '<span class="pill-low">● Certified Low Risk</span>',
            "CERTIFIED_HIGH_RISK": '<span class="pill-high">● Certified High Risk</span>',
            "UNCERTAIN_ABSTAIN": '<span class="pill-gray">● Gray Zone (Uncertain)</span>',
            "OUT_OF_DISTRIBUTION": '<span class="pill-gray">● Out-of-Distribution Profile</span>',
        },
        "opts": {
            "gender": {"male": "Male", "female": "Female"},
            "cmv": {"present": "Positive", "absent": "Negative"},
            "disease": {
                "Leukemia": "Leukemia",
                "chronic": "Chronic leukemia",
                "lymphoma": "Lymphoma",
                "nonmalignant": "Non-malignant",
            },
            "disease_group": {"malignant": "Malignant", "nonmalignant": "Non-malignant"},
            "rh": {"plus": "Positive (+)", "minus": "Negative (-)"},
            "mismatch": {"matched": "Matched", "mismatched": "Mismatched"},
            "source": {"peripheral_blood": "Peripheral blood", "bone_marrow": "Bone marrow"},
            "yesno": {"yes": "Yes (<35y)", "no": "No (≥35y)"},
        },
    },
}

# ==============================================================================
# ESTILO CLÍNICO EHR
# ==============================================================================
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background-color: #F4F7FA;
        color: #0F172A;
    }
    [data-testid="stHeader"] {
        background-color: rgba(244, 247, 250, 0.85);
    }
    [data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-testid="stTextInputRootElement"],
    [data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [data-testid="stTextInput"] button,
    [data-testid="stSidebar"] [role="combobox"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSidebar"] [data-testid="stTextInputRootElement"] {
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] input::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] svg,
    [data-testid="stSidebar"] [data-testid="stTextInput"] svg {
        background-color: transparent !important;
        fill: #CBD5E1 !important;
        color: #CBD5E1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details {
        background-color: #111C33 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border-radius: 7px !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary * {
        background-color: transparent !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
        fill: #CBD5E1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {
        background-color: transparent !important;
        color: #38BDF8 !important;
        font-weight: 700 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 1.15rem 1.25rem !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E2E8F0;
        padding: 5px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 8px 18px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0F4C81 !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
    }
    .kpi-number {
        font-size: 2.75rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }
    .pill-low {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .pill-gray {
        display: inline-block;
        background-color: #FEF9C3;
        color: #854D0E;
        border: 1px solid #FDE047;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .pill-high {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .outcome-card-no {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 10px;
        padding: 14px 16px;
        height: 100%;
    }
    .outcome-card-yes {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-radius: 10px;
        padding: 14px 16px;
        height: 100%;
    }
    .neighbor-row {
        font-size: 0.84rem;
        padding: 6px 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.35);
        color: #1E293B;
    }
    .neighbor-row:last-child {
        border-bottom: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BUILTIN_CASES = [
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


def load_available_cases() -> list[dict]:
    try:
        r = requests.get(f"{API_URL}/test-cases", timeout=3)
        if r.status_code == 200:
            cases = r.json().get("cases", [])
            if cases:
                return cases
    except Exception:
        pass

    local_file = Path("artifacts/test_cases.json")
    if local_file.exists():
        with open(local_file, "r", encoding="utf-8") as f:
            return json.load(f)

    return BUILTIN_CASES


test_cases = load_available_cases()
cases_by_id = {c["case_id"]: c for c in test_cases}

HLA_FLOAT_TO_STR = {1.0: "10/10", 0.9: "9/10", 0.8: "8/10", 0.7: "7/10"}
HLA_STR_TO_FLOAT = {"10/10": 1.0, "9/10": 0.9, "8/10": 0.8, "7/10": 0.7}

RECIPIENT_FEATURE_KEYS = [
    "disease",
    "disease_group",
    "recipient_age",
    "recipient_body_mass",
    "recipient_gender",
    "recipient_CMV",
    "recipient_ABO",
    "recipient_rh",
]

def sync_manual_donor_from_base():
    st.session_state["man_hla_str"] = st.session_state["base_hla_str"]
    st.session_state["man_hla_mismatch"] = st.session_state["base_hla_mismatch"]
    st.session_state["man_stem_cell_source"] = st.session_state["base_stem_cell_source"]
    st.session_state["man_donor_age_below_35"] = st.session_state["base_donor_age_below_35"]
    st.session_state["man_donor_CMV"] = st.session_state["base_donor_CMV"]
    st.session_state["man_donor_ABO"] = st.session_state["base_donor_ABO"]
    st.session_state["man_CD34"] = float(st.session_state["base_CD34"])


def apply_case_to_session(case_dict: dict):
    st.session_state["base_recipient_age"] = float(case_dict["recipient_age"])
    st.session_state["base_recipient_body_mass"] = float(case_dict["recipient_body_mass"])
    st.session_state["base_recipient_gender"] = case_dict["recipient_gender"]
    st.session_state["base_recipient_CMV"] = case_dict["recipient_CMV"]
    st.session_state["base_disease"] = case_dict["disease"]
    st.session_state["base_disease_group"] = case_dict["disease_group"]
    st.session_state["base_recipient_ABO"] = str(case_dict["recipient_ABO"])
    st.session_state["base_recipient_rh"] = case_dict["recipient_rh"]

    hla_val = round(float(case_dict["HLA_match"]), 1)
    st.session_state["base_hla_str"] = HLA_FLOAT_TO_STR.get(hla_val, "10/10")
    st.session_state["base_hla_mismatch"] = case_dict["HLA_mismatch"]
    st.session_state["base_stem_cell_source"] = case_dict["stem_cell_source"]
    st.session_state["base_donor_age_below_35"] = case_dict["donor_age_below_35"]
    st.session_state["base_donor_CMV"] = case_dict["donor_CMV"]
    st.session_state["base_donor_ABO"] = str(case_dict["donor_ABO"])
    st.session_state["base_CD34"] = float(case_dict["CD34_x1e6_per_kg"])
    st.session_state["ground_truth_agvhd"] = case_dict.get("ground_truth_agvhd")

    sync_manual_donor_from_base()


def apply_counterfactual_to_manual(profile: dict):
    hla_val = round(float(profile["HLA_match"]), 1)
    st.session_state["man_hla_str"] = HLA_FLOAT_TO_STR.get(hla_val, "10/10")
    st.session_state["man_hla_mismatch"] = profile["HLA_mismatch"]
    st.session_state["man_stem_cell_source"] = profile["stem_cell_source"]
    st.session_state["man_donor_age_below_35"] = profile["donor_age_below_35"]
    st.session_state["man_donor_CMV"] = profile["donor_CMV"]
    st.session_state["man_donor_ABO"] = str(profile["donor_ABO"])


if "app_initialized" not in st.session_state:
    apply_case_to_session(test_cases[0])
    st.session_state["selected_case_id"] = test_cases[0]["case_id"]
    st.session_state["ui_lang_label"] = "Español"
    st.session_state["app_initialized"] = True


def on_case_selected():
    cid = st.session_state["selected_case_id"]
    if cid in cases_by_id:
        apply_case_to_session(cases_by_id[cid])
    else:
        st.session_state["ground_truth_agvhd"] = None


# ==============================================================================
# CACHÉ DE LLAMADAS A LA API (INCLUYE IDIOMA EN LA CLAVE DE CACHÉ)
# ==============================================================================
@st.cache_data(show_spinner=False)
def cached_recommend_donor(payload_json: str, top_k: int) -> dict:
    resp = requests.post(
        f"{API_URL}/recommend-donor",
        params={"top_k": top_k},
        data=payload_json,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(show_spinner=False)
def cached_predict_manual(payload_json: str) -> dict:
    resp = requests.post(
        f"{API_URL}/predict",
        data=payload_json,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(show_spinner=False)
def cached_similar_patients(
    payload_json: str,
    min_similarity: float,
    selected_features: tuple[str, ...] = (),
) -> dict:
    params: dict = {"min_similarity": min_similarity}
    if selected_features:
        params["selected_features"] = list(selected_features)
    resp = requests.post(
        f"{API_URL}/similar-patients",
        params=params,
        data=payload_json,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(show_spinner=False)
def cached_empirical_support(
    payload_json: str,
    min_recipient_sim: float,
    min_donor_sim: float,
    selected_features: tuple[str, ...] = (),
) -> dict:
    params: dict = {
        "min_recipient_sim": min_recipient_sim,
        "min_donor_sim": min_donor_sim,
    }
    if selected_features:
        params["selected_features"] = list(selected_features)
    resp = requests.post(
        f"{API_URL}/empirical-support",
        params=params,
        data=payload_json,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ==============================================================================
# FUNCIONES DE VISUALIZACIÓN CLÍNICA (PLOTLY LOCALIZADO)
# ==============================================================================
def build_bullet_chart(
    prob_pct: float,
    cohort_pct: float,
    low_cut_pct: float,
    high_cut_pct: float,
    t: dict,
) -> go.Figure:
    fig = go.Figure()

    zones = [
        (t["zone_low"], 0.0, low_cut_pct, "#BBF7D0"),
        (t["zone_gray"], low_cut_pct, high_cut_pct, "#FEF08A"),
        (t["zone_high"], high_cut_pct, 100.0, "#FECACA"),
    ]
    for label, start, end, color in zones:
        fig.add_trace(
            go.Bar(
                x=[end - start],
                y=["Risk"],
                base=start,
                orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=1.5)),
                name=label,
                hovertemplate=f"<b>{label}</b>: {start:.1f}% – {end:.1f}%<extra></extra>",
                showlegend=False,
            )
        )

    fig.add_shape(
        type="line",
        x0=cohort_pct, x1=cohort_pct,
        y0=-0.38, y1=0.38,
        line=dict(color="#64748B", width=2, dash="dot"),
    )
    fig.add_annotation(
        x=cohort_pct, y=-0.46,
        text=t["cohort_annot"].format(pct=cohort_pct),
        showarrow=False,
        font=dict(size=11, color="#475569"),
    )

    fig.add_shape(
        type="line",
        x0=prob_pct, x1=prob_pct,
        y0=-0.34, y1=0.34,
        line=dict(color="#0F172A", width=3.5),
    )
    fig.add_trace(
        go.Scatter(
            x=[prob_pct],
            y=["Risk"],
            mode="markers",
            marker=dict(symbol="diamond", size=14, color="#0F172A", line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"{t['patient_annot'].format(pct=prob_pct)}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=prob_pct, y=0.47,
        text=t["patient_annot"].format(pct=prob_pct),
        showarrow=False,
        bgcolor="#0F172A",
        font=dict(size=11, color="#FFFFFF"),
        borderpad=4,
    )

    fig.update_layout(
        barmode="stack",
        height=165,
        margin=dict(l=6, r=6, t=28, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 100],
            tickvals=[0, round(low_cut_pct, 1), round(high_cut_pct, 1), 100],
            ticktext=["0%", f"{low_cut_pct:.1f}%", f"{high_cut_pct:.1f}%", "100%"],
            tickfont=dict(size=11, color="#475569"),
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(visible=False, range=[-0.62, 0.65]),
    )
    return fig


def build_shap_chart(active_features: list[dict], base_prob: float, pred_prob: float, t: dict) -> go.Figure:
    feats_plot = list(reversed(active_features))
    y_labels = [f["active_feature_label"] for f in feats_plot]
    x_vals = [f["impact_pct"] for f in feats_plot]
    bar_colors = ["#EF4444" if v > 0 else "#2563EB" for v in x_vals]
    bar_texts = [f"{v:+.2f}%" for v in x_vals]

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=bar_colors,
            text=bar_texts,
            textposition="outside",
            textfont=dict(size=11, color="#1E293B"),
            hovertemplate=t["shap_hover"],
        )
    )
    max_x = max([abs(v) for v in x_vals] + [2.0]) * 1.32
    fig.add_vline(x=0, line_width=1.5, line_color="#334155")
    fig.update_layout(
        title=dict(
            text=(
                f"<b>{t['shap_title']}</b><br>"
                f"<span style='font-size:12px;color:#64748B;'>{t['shap_sub'].format(base=base_prob * 100, pred=pred_prob * 100)}</span>"
            ),
            font=dict(size=15, color="#0F172A"),
        ),
        xaxis=dict(
            title=t["shap_xaxis"],
            range=[-max_x, max_x],
            gridcolor="#F1F5F9",
            tickfont=dict(size=11, color="#475569"),
        ),
        yaxis=dict(title="", tickfont=dict(size=12, color="#1E293B")),
        height=445,
        margin=dict(l=10, r=35, t=62, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_dumbbell_chart(orig_prob_pct: float, recs: list[dict], safe_cut_pct: float, t: dict) -> go.Figure:
    fig = go.Figure()

    fig.add_vrect(
        x0=0, x1=safe_cut_pct,
        fillcolor="#DCFCE7", opacity=0.45, layer="below", line_width=0,
    )
    fig.add_vline(
        x=safe_cut_pct,
        line_width=2, line_dash="dash", line_color="#16A34A",
    )
    fig.add_annotation(
        x=safe_cut_pct,
        y=1.03,
        xref="x",
        yref="paper",
        text=t["db_thresh"].format(cut=safe_cut_pct),
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        bgcolor="#DCFCE7",
        bordercolor="#86EFAC",
        borderwidth=1,
        borderpad=3,
        font=dict(size=11, color="#15803D"),
    )

    labels = []
    orig_x = []
    new_x = []
    new_texts = []

    for idx, rec in enumerate(reversed(recs), start=1):
        rank_num = len(recs) - idx + 1
        changes_list = rec.get("donor_changes") or rec.get("donor_changes_es", [])
        changes_short = " + ".join(changes_list)
        if len(changes_short) > 58:
            changes_short = changes_short[:55] + "..."
        lbl = (
            f"{t['db_strat'].format(rank=rank_num, n=rec['sparsity'])}<br>"
            f"<span style='font-size:11px;color:#475569;'>{changes_short}</span>"
        )
        labels.append(lbl)

        np_pct = rec["prob_agvhd"] * 100.0
        drop_pct = rec["risk_reduction"] * 100.0
        orig_x.append(orig_prob_pct)
        new_x.append(np_pct)
        new_texts.append(f"<b>{np_pct:.1f}%</b> (-{drop_pct:.1f} pts)")

    for y_lbl, x0, x1 in zip(labels, orig_x, new_x):
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y_lbl, y_lbl],
                mode="lines",
                line=dict(color="#94A3B8", width=2.5),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=orig_x,
            y=labels,
            mode="markers",
            name=t["db_orig"],
            marker=dict(color="#94A3B8", size=12, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"{t['db_orig']}: %{{x:.1f}}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=new_x,
            y=labels,
            mode="markers+text",
            name=t["db_rec"],
            text=new_texts,
            textposition="bottom center",
            textfont=dict(size=11, color="#15803D"),
            marker=dict(color="#16A34A", size=14, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"{t['db_rec']}: %{{x:.1f}}%<extra></extra>",
        )
    )

    max_range = max(orig_prob_pct + 12.0, 85.0)
    fig.update_layout(
        height=max(270, 84 * len(recs) + 85),
        margin=dict(l=10, r=25, t=72, b=32),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title=t["db_xaxis"],
            range=[0, min(100, max_range)],
            gridcolor="#F1F5F9",
            tickfont=dict(size=11, color="#475569"),
        ),
        yaxis=dict(
            title="",
            tickfont=dict(size=12, color="#0F172A"),
            range=[-0.55, len(labels) - 0.35],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.15,
            xanchor="right",
            x=1,
        ),
    )
    return fig


def build_comparative_shap_chart(
    base_shap: dict,
    man_shap: dict,
    prob_eich: float,
    man_prob: float,
    t: dict,
) -> go.Figure:
    orig_map = {f["feature_key"]: f for f in base_shap["active_features"]}
    man_feats_sorted = list(reversed(man_shap["active_features"]))

    y_comp, x_orig, x_man = [], [], []
    for f in man_feats_sorted:
        fkey = f["feature_key"]
        o_item = orig_map[fkey]
        if o_item["active_feature_label"] != f["active_feature_label"]:
            lbl = f"★ {f['active_feature_label']} ({t['comp_was']} {o_item['active_feature_label'].split(': ')[-1]})"
        else:
            lbl = f["active_feature_label"]
        y_comp.append(lbl)
        x_orig.append(o_item["impact_pct"])
        x_man.append(f["impact_pct"])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=t["db_orig"],
            y=y_comp,
            x=x_orig,
            orientation="h",
            marker_color="#94A3B8",
            hovertemplate=f"<b>%{{y}}</b><br>{t['db_orig']}: %{{x:+.2f}} pts<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=t["db_rec"],
            y=y_comp,
            x=x_man,
            orientation="h",
            marker_color=["#EF4444" if v > 0 else "#16A34A" for v in x_man],
            text=[f"{v:+.2f}%" for v in x_man],
            textposition="outside",
            textfont=dict(size=11, color="#1E293B"),
            hovertemplate="<b>%{y}</b><br>%{x:+.2f} pts<extra></extra>",
        )
    )

    max_comp = max([abs(v) for v in (x_orig + x_man)] + [2.0]) * 1.35
    fig.add_vline(x=0, line_width=1.5, line_color="#334155")
    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                f"<b>{t['comp_shap_title']}</b><br>"
                f"<span style='font-size:12px;color:#64748B;'>{t['comp_shap_sub'].format(orig=prob_eich * 100, man=man_prob * 100)}</span>"
            ),
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(
            title=t["shap_xaxis"],
            range=[-max_comp, max_comp],
            gridcolor="#F1F5F9",
        ),
        yaxis=dict(title="", tickfont=dict(size=11, color="#1E293B")),
        height=490,
        margin=dict(l=10, r=35, t=62, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

def build_empirical_support_chart(support_data: dict, t: dict) -> go.Figure:
    points = support_data.get("all_points", [])
    r_cut = float(support_data["min_recipient_sim_pct"])
    d_cut = float(support_data["min_donor_sim_pct"])
    n_quad = int(support_data["total_in_quadrant"])

    groups = {
        "no_out": [p for p in points if p["outcome"] == 0 and not p["in_support_quadrant"]],
        "yes_out": [p for p in points if p["outcome"] == 1 and not p["in_support_quadrant"]],
        "no_in": [p for p in points if p["outcome"] == 0 and p["in_support_quadrant"]],
        "yes_in": [p for p in points if p["outcome"] == 1 and p["in_support_quadrant"]],
    }

    def _hover_text(p: dict) -> str:
        out_lbl = t["emp_out_no"] if p["outcome"] == 0 else t["emp_out_yes"]
        return (
            f"<b>{p['case_id']}</b> ({out_lbl})<br>"
            f"{t['emp_xaxis']}: {p['recipient_similarity_pct']:.1f}%<br>"
            f"{t['emp_yaxis']}: {p['donor_similarity_pct']:.1f}%<br>"
            f"{t['rec_lbl']}: {p['recipient_summary']}<br>"
            f"{t['don_lbl']}: {p['donor_summary']}"
        )

    fig = go.Figure()

    # Cuadrante superior derecho (zona de soporte empírico simultáneo)
    fig.add_shape(
        type="rect",
        x0=r_cut, x1=103,
        y0=d_cut, y1=103,
        fillcolor="rgba(14, 165, 233, 0.11)",
        line=dict(width=0),
        layer="below",
    )
    fig.add_vline(x=r_cut, line_width=1.6, line_dash="dash", line_color="#0284C7")
    fig.add_hline(y=d_cut, line_width=1.6, line_dash="dash", line_color="#0284C7")

    fig.add_annotation(
        x=min(99.5, (r_cut + 102.0) / 2.0),
        y=101.2,
        text=f"<b>{t['emp_quad_annot'].format(n=n_quad)}</b>",
        showarrow=False,
        font=dict(size=11, color="#0369A1"),
        bgcolor="rgba(224, 242, 254, 0.85)",
        borderpad=3,
    )

    trace_specs = [
        ("no_out", t["emp_leg_no_out"], "#86EFAC", 7, 0.45, "#FFFFFF", 0.5),
        ("yes_out", t["emp_leg_yes_out"], "#FCA5A5", 7, 0.45, "#FFFFFF", 0.5),
        ("no_in", t["emp_leg_no_in"], "#16A34A", 12, 0.95, "#0F172A", 1.3),
        ("yes_in", t["emp_leg_yes_in"], "#DC2626", 12, 0.95, "#0F172A", 1.3),
    ]

    for key, name, color, size, opacity, line_col, line_w in trace_specs:
        grp = groups[key]
        fig.add_trace(
            go.Scatter(
                x=[p["recipient_similarity_pct"] for p in grp],
                y=[p["donor_similarity_pct"] for p in grp],
                mode="markers",
                name=name,
                text=[_hover_text(p) for p in grp],
                hovertemplate="%{text}<extra></extra>",
                marker=dict(
                    color=color,
                    size=size,
                    opacity=opacity,
                    line=dict(color=line_col, width=line_w),
                ),
            )
        )

    fig.update_layout(
        height=390,
        margin=dict(l=12, r=18, t=42, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(
            title=t["emp_xaxis"],
            range=[0, 104],
            gridcolor="#F1F5F9",
            tickfont=dict(size=11, color="#475569"),
        ),
        yaxis=dict(
            title=t["emp_yaxis"],
            range=[0, 105],
            gridcolor="#F1F5F9",
            tickfont=dict(size=11, color="#475569"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
    )
    return fig

# ==============================================================================
# BARRA LATERAL (SELECTOR DE IDIOMA + IDENTIDAD PREXIT-aGvHD + AGENTE LLM)
# ==============================================================================
with st.sidebar:
    selected_lang_label = st.radio(
        "🌐 Idioma / Language",
        options=["Español", "English"],
        horizontal=True,
        key="ui_lang_label",
    )
    lang = "es" if selected_lang_label == "Español" else "en"
    t = I18N[lang]

    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:12px; padding-top:6px; padding-bottom:12px; border-bottom:1px solid #1E293B;">
            <svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                <circle cx="20" cy="20" r="18" stroke="#38BDF8" stroke-width="2" fill="#0F2942"/>
                <circle cx="20" cy="20" r="7" fill="#38BDF8" fill-opacity="0.85"/>
                <circle cx="11" cy="12" r="2.5" fill="#7DD3FC"/>
                <circle cx="29" cy="13" r="2" fill="#7DD3FC"/>
                <circle cx="28" cy="28" r="2.8" fill="#7DD3FC"/>
                <path d="M13 13.5L16.5 16.5M26.5 14.5L24 17M25.5 26L23.5 23.5" stroke="#38BDF8" stroke-width="1.3"/>
            </svg>
            <div>
                <div style="font-size:1.08rem; font-weight:800; letter-spacing:0.3px; color:#F8FAFC !important;">PREXIT-aGvHD</div>
                <div style="font-size:0.74rem; color:#94A3B8 !important; line-height:1.25;">{t['brand_sub']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(t["sidebar_case_header"])
    custom_sentinel = "__CUSTOM_CASE__"
    selected_id = st.selectbox(
        t["sidebar_case_select"],
        options=list(cases_by_id.keys()) + [custom_sentinel],
        format_func=lambda cid: t["custom_case_opt"] if cid == custom_sentinel else cid,
        key="selected_case_id",
        on_change=on_case_selected,
    )

    gt = st.session_state.get("ground_truth_agvhd")
    if gt is not None:
        if gt == 1:
            st.markdown(
                f"<div style='background:#450A0A; border:1px solid #991B1B; padding:8px 12px; border-radius:8px; font-size:0.84rem;'>"
                f"{t['gt_pos']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='background:#052E16; border:1px solid #166534; padding:8px 12px; border-radius:8px; font-size:0.84rem;'>"
                f"{t['gt_neg']}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    top_k = st.slider(t["top_k_slider"], min_value=1, max_value=8, value=5)

    st.markdown("---")
    with st.expander(t["llm_expander"], expanded=False):
        llm_provider = st.selectbox(
            t["llm_provider"],
            options=[
                "gemma",
                "gemma_31b",
                "gemma_hf",
                "groq",
                "gemini",
                "huggingface",
                "local_onprem",
            ],
            format_func=lambda x: {
                "gemma": "Gemma 4 26B-A4B (Open-Source · Google AI)",
                "gemma_31b": "Gemma 4 31B Dense (Open-Source · Google AI)",
                "gemma_hf": "Gemma 4 26B-A4B (Hugging Face Router)",
                "groq": "Groq (Llama 3.3 70B)",
                "gemini": "Google AI Studio (Gemini 2.5 Flash)",
                "huggingface": "Hugging Face Router (Qwen 2.5 72B)",
                "local_onprem": "Servidor Local Hospitalario (Ollama / vLLM)",
            }[x],
            key="llm_provider",
        )
        if llm_provider == "local_onprem":
            st.caption(t["llm_hint_local"])
        else:
            if llm_provider.startswith("gemma"):
                st.caption(t["llm_hint_gemma"])
            llm_api_key = st.text_input(
                t["llm_api_key"],
                type="password",
                placeholder="AIza... / hf_... / gsk_...",
                key="llm_api_key",
            )

    with st.expander(t["audit_expander"]):
        st.markdown(t["audit_body"])

# ==============================================================================
# CABECERA SUPERIOR Y PESTAÑAS PRINCIPALES
# ==============================================================================
st.markdown(
    f"{t['main_title']}\n"
    f"<span style='color:#475569; font-size:0.95rem;'>{t['main_sub']}</span>",
    unsafe_allow_html=True,
)

tab_risk, tab_cf, tab_agent = st.tabs([t["tab_1"], t["tab_2"], t["tab_3"]])
opts = t["opts"]

# ==============================================================================
# PESTAÑA 1: 15 VARIABLES + ESTRATIFICACIÓN LINEAL + SHAP + SIMILITUD
# ==============================================================================
with tab_risk:
    with st.container(border=True):
        st.markdown(t["patient_card_title"])
        col_rec, col_don = st.columns(2, gap="large")

        with col_rec:
            st.caption(t["rec_caption"])
            r1, r2, r3, r4 = st.columns(4)
            recipient_age = r1.number_input(t["lbl_age"], 0.1, 25.0, step=0.5, key="base_recipient_age")
            recipient_body_mass = r2.number_input(t["lbl_weight"], 3.0, 140.0, step=1.0, key="base_recipient_body_mass")
            recipient_gender = r3.selectbox(
                t["lbl_sex"], ["male", "female"],
                format_func=lambda v: opts["gender"][v],
                key="base_recipient_gender",
            )
            recipient_CMV = r4.selectbox(
                t["lbl_rec_cmv"], ["present", "absent"],
                format_func=lambda v: opts["cmv"][v],
                key="base_recipient_CMV",
            )

            r5, r6, r7, r8 = st.columns(4)
            disease = r5.selectbox(
                t["lbl_disease"], ["Leukemia", "chronic", "lymphoma", "nonmalignant"],
                format_func=lambda v: opts["disease"][v],
                key="base_disease",
            )
            disease_group = r6.selectbox(
                t["lbl_disease_grp"], ["malignant", "nonmalignant"],
                format_func=lambda v: opts["disease_group"][v],
                key="base_disease_group",
            )
            recipient_ABO = r7.selectbox(t["lbl_rec_abo"], ["0", "A", "B", "AB"], key="base_recipient_ABO")
            recipient_rh = r8.selectbox(
                t["lbl_rec_rh"], ["plus", "minus"],
                format_func=lambda v: opts["rh"][v],
                key="base_recipient_rh",
            )

        with col_don:
            st.caption(t["don_caption"])
            d1, d2, d3, d4 = st.columns(4)
            hla_str = d1.selectbox(t["lbl_hla_match"], ["10/10", "9/10", "8/10", "7/10"], key="base_hla_str")
            HLA_match = HLA_STR_TO_FLOAT[hla_str]
            HLA_mismatch = d2.selectbox(
                t["lbl_hla_mismatch"], ["matched", "mismatched"],
                format_func=lambda v: opts["mismatch"][v],
                key="base_hla_mismatch",
            )
            stem_cell_source = d3.selectbox(
                t["lbl_source"], ["peripheral_blood", "bone_marrow"],
                format_func=lambda v: opts["source"][v],
                key="base_stem_cell_source",
            )
            donor_age_below_35 = d4.selectbox(
                t["lbl_donor_age"], ["yes", "no"],
                format_func=lambda v: opts["yesno"][v],
                key="base_donor_age_below_35",
            )

            d5, d6, d7 = st.columns([1, 1, 1.3])
            donor_CMV = d5.selectbox(
                t["lbl_donor_cmv"], ["present", "absent"],
                format_func=lambda v: opts["cmv"][v],
                key="base_donor_CMV",
            )
            donor_ABO = d6.selectbox(t["lbl_donor_abo"], ["0", "A", "B", "AB"], key="base_donor_ABO")
            CD34_x1e6_per_kg = d7.number_input(t["lbl_cd34"], 0.5, 80.0, step=0.5, key="base_CD34")

    base_patient_payload = {
        "case_id": None if selected_id == custom_sentinel else selected_id,
        "ground_truth_agvhd": gt,
        "lang": lang,
        "recipient_age": recipient_age,
        "recipient_gender": recipient_gender,
        "recipient_ABO": recipient_ABO,
        "recipient_rh": recipient_rh,
        "recipient_CMV": recipient_CMV,
        "recipient_body_mass": recipient_body_mass,
        "disease": disease,
        "disease_group": disease_group,
        "donor_ABO": donor_ABO,
        "donor_age_below_35": donor_age_below_35,
        "donor_CMV": donor_CMV,
        "stem_cell_source": stem_cell_source,
        "HLA_match": HLA_match,
        "HLA_mismatch": HLA_mismatch,
        "CD34_x1e6_per_kg": CD34_x1e6_per_kg,
    }

    try:
        base_result = cached_recommend_donor(
            json.dumps(base_patient_payload, sort_keys=True), top_k
        )
    except Exception as exc:
        st.error(t["api_err"].format(url=API_URL, exc=exc))
        st.stop()

    curr_assess = base_result["current_assessment"]
    base_shap = base_result["shap_explanation"]
    prob_eich = curr_assess["prob_agvhd"]
    cohort_base_prob = base_shap["base_probability"]
    net_effect = base_shap["net_patient_effect"]
    safe_cutoff = curr_assess["thresholds"]["high_risk_cutoff"]
    risk_cutoff = curr_assess["thresholds"]["low_risk_cutoff"]
    pill_html = t["status_pills"].get(curr_assess["clinical_status"], "")

    left_card_col, right_card_col = st.columns([1, 1.42], gap="medium")

    with left_card_col:
        with st.container(border=True):
            st.markdown(t["risk_card_title"])
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:14px; margin-top:8px; margin-bottom:6px;">
                    <span class="kpi-number">{prob_eich * 100:.1f}%</span>
                    {pill_html}
                </div>
                <div style="font-size:0.88rem; color:#475569; margin-bottom:10px;">
                    {t['vs_cohort'].format(delta=net_effect * 100, base=cohort_base_prob * 100)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_bullet = build_bullet_chart(
                prob_pct=prob_eich * 100.0,
                cohort_pct=cohort_base_prob * 100.0,
                low_cut_pct=safe_cutoff * 100.0,
                high_cut_pct=risk_cutoff * 100.0,
                t=t,
            )
            st.plotly_chart(fig_bullet, use_container_width=True, config={"displayModeBar": False})

            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; font-size:0.80rem; color:#475569; border-top:1px solid #F1F5F9; padding-top:10px;">
                    <span>{t['legend_low'].format(cut=safe_cutoff * 100)}</span>
                    <span>{t['legend_gray'].format(low=safe_cutoff * 100, high=risk_cutoff * 100)}</span>
                    <span>{t['legend_high'].format(cut=risk_cutoff * 100)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if curr_assess["clinical_status"] == "UNCERTAIN_ABSTAIN":
                st.info(t["uncertain_info"])

    with right_card_col:
        with st.container(border=True):
            fig_shap = build_shap_chart(base_shap["active_features"], cohort_base_prob, prob_eich, t=t)
            st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})

    # Tarjeta inferior: Similitud de Pacientes Históricos (con selección dinámica de variables del receptor)
    with st.container(border=True):
        sim_head_l, sim_head_r = st.columns([1.8, 1.2])
        with sim_head_l:
            st.markdown(t["sim_title"])
            st.caption(t["sim_caption"])
        with sim_head_r:
            min_sim_pct = st.slider(
                t["sim_slider"],
                min_value=50,
                max_value=98,
                value=75,
                step=1,
            )

        st.session_state.setdefault("sim_selected_rec_feats", list(RECIPIENT_FEATURE_KEYS))
        selected_rec_feats = st.multiselect(
            t["sim_feats_label"],
            options=RECIPIENT_FEATURE_KEYS,
            format_func=lambda k: t["rec_feat_labels"][k],
            key="sim_selected_rec_feats",
        )

        if not selected_rec_feats:
            st.warning(t["sim_feats_empty_warn"])
            sim_data = None
        else:
            if len(selected_rec_feats) < 3:
                st.caption(f"ℹ️ {t['sim_feats_few_note']}")

            try:
                sim_data = cached_similar_patients(
                    json.dumps(base_patient_payload, sort_keys=True),
                    min_similarity=min_sim_pct / 100.0,
                    selected_features=tuple(sorted(selected_rec_feats)),
                )
            except Exception as exc:
                st.warning(t["sim_err"].format(exc=exc))
                sim_data = None

        if sim_data:
            total_sim = sim_data["total_similar_found"]
            no_info = sim_data["no_agvhd"]
            yes_info = sim_data["yes_agvhd"]

            if total_sim == 0:
                st.warning(t["sim_empty"].format(min_sim=min_sim_pct, pool=sim_data["cohort_pool_size"]))
            else:
                st.caption(
                    f"{t['sim_found'].format(total=total_sim, min_sim=min_sim_pct)} "
                    f"({t['sim_feats_active_tag'].format(n=len(selected_rec_feats))})"
                )
                out_col1, out_col2 = st.columns(2, gap="medium")

                with out_col1:
                    rows_html = ""
                    for item in no_info["cases"][:6]:
                        rows_html += (
                            f"<div class='neighbor-row'>"
                            f"<b>{item['case_id']}</b> · <span style='color:#15803D;font-weight:700;'>{item['similarity_pct']:.1f}% {t['sim_tag']}</span><br>"
                            f"<span style='color:#475569;'>{t['rec_lbl']}: {item['recipient_summary']}</span><br>"
                            f"<span style='color:#0F172A;'>{t['don_lbl']}: {item['donor_summary']}</span>"
                            f"</div>"
                        )
                    if not rows_html:
                        rows_html = f"<div style='color:#64748B;font-size:0.85rem;'>{t['out_no_empty']}</div>"
                    elif no_info["count"] > 6:
                        rows_html += f"<div style='color:#15803D;font-size:0.82rem;margin-top:6px;'>{t['out_no_more'].format(extra=no_info['count'] - 6)}</div>"

                    st.markdown(
                        f"""
                        <div class="outcome-card-no">
                            <div style="font-weight:700; color:#166534; font-size:0.98rem; margin-bottom:8px;">
                                {t['out_no_title'].format(count=no_info['count'], pct=no_info['pct'])}
                            </div>
                            {rows_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with out_col2:
                    rows_html = ""
                    for item in yes_info["cases"][:6]:
                        rows_html += (
                            f"<div class='neighbor-row'>"
                            f"<b>{item['case_id']}</b> · <span style='color:#B91C1C;font-weight:700;'>{item['similarity_pct']:.1f}% {t['sim_tag']}</span><br>"
                            f"<span style='color:#475569;'>{t['rec_lbl']}: {item['recipient_summary']}</span><br>"
                            f"<span style='color:#0F172A;'>{t['don_lbl']}: {item['donor_summary']}</span>"
                            f"</div>"
                        )
                    if not rows_html:
                        rows_html = f"<div style='color:#64748B;font-size:0.85rem;'>{t['out_yes_empty']}</div>"
                    elif yes_info["count"] > 6:
                        rows_html += f"<div style='color:#B91C1C;font-size:0.82rem;margin-top:6px;'>{t['out_yes_more'].format(extra=yes_info['count'] - 6)}</div>"

                    st.markdown(
                        f"""
                        <div class="outcome-card-yes">
                            <div style="font-weight:700; color:#991B1B; font-size:0.98rem; margin-bottom:8px;">
                                {t['out_yes_title'].format(count=yes_info['count'], pct=yes_info['pct'])}
                            </div>
                            {rows_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ==============================================================================
# PESTAÑA 2: CONTRAFACTUALES (DUMBBELL) + SIMULADOR MANUAL EN TIEMPO REAL
# ==============================================================================
with tab_cf:
    with st.container(border=True):
        st.markdown(t["cf_title"].format(prob=prob_eich * 100.0))
        recs = base_result["recommendations"]

        if curr_assess["clinical_status"] == "CERTIFIED_LOW_RISK":
            st.success(t["cf_already_safe"].format(prob=prob_eich * 100.0, cut=safe_cutoff * 100.0))
        elif not recs:
            st.warning(t["cf_none"].format(n=base_result["total_candidates_evaluated"], cut=safe_cutoff * 100.0))
        else:
            st.caption(t["cf_found"].format(n=base_result["certified_safe_donors_found"], cut=safe_cutoff * 100.0))
            fig_db = build_dumbbell_chart(prob_eich * 100.0, recs, safe_cutoff * 100.0, t=t)
            st.plotly_chart(fig_db, use_container_width=True, config={"displayModeBar": False})

            for idx, rec in enumerate(recs, start=1):
                new_p = rec["prob_agvhd"]
                drop_p = rec["risk_reduction"]
                changes_list = rec.get("donor_changes") or rec.get("donor_changes_es", [])
                changes_str = " | ".join(changes_list)

                c_info, c_metrics, c_btn = st.columns([2.5, 1.3, 0.9])
                with c_info:
                    st.markdown(t["strat_row"].format(idx=idx, changes=changes_str))
                with c_metrics:
                    st.markdown(
                        f"**{prob_eich * 100:.1f}% → {new_p * 100:.1f}%** (`-{drop_p * 100:.1f} pts`)"
                    )
                with c_btn:
                    st.button(
                        t["btn_load_sim"],
                        key=f"btn_apply_cf_{idx}",
                        on_click=apply_counterfactual_to_manual,
                        args=(rec["candidate_profile"],),
                        use_container_width=True,
                    )

    # B. SIMULADOR MANUAL EN TIEMPO REAL
    with st.container(border=True):
        head_l, head_r = st.columns([2.6, 1])
        with head_l:
            st.markdown(t["sim_man_title"])
            st.caption(t["sim_man_cap"])
        with head_r:
            st.button(
                t["btn_restore"],
                on_click=sync_manual_donor_from_base,
                use_container_width=True,
            )

        sim_left, sim_right = st.columns([1, 1.45], gap="large")

        with sim_left:
            st.caption(t["sim_man_sub"])
            m1, m2 = st.columns(2)
            man_hla_str = m1.selectbox(t["lbl_hla_match"], ["10/10", "9/10", "8/10", "7/10"], key="man_hla_str")
            man_hla_match = HLA_STR_TO_FLOAT[man_hla_str]
            man_hla_mismatch = m2.selectbox(
                t["lbl_hla_mismatch"], ["matched", "mismatched"],
                format_func=lambda v: opts["mismatch"][v],
                key="man_hla_mismatch",
            )

            m3, m4 = st.columns(2)
            man_source = m3.selectbox(
                t["lbl_source"], ["peripheral_blood", "bone_marrow"],
                format_func=lambda v: opts["source"][v],
                key="man_stem_cell_source",
            )
            man_age35 = m4.selectbox(
                t["lbl_donor_age"], ["yes", "no"],
                format_func=lambda v: opts["yesno"][v],
                key="man_donor_age_below_35",
            )

            m5, m6 = st.columns(2)
            man_cmv = m5.selectbox(
                t["lbl_donor_cmv"], ["present", "absent"],
                format_func=lambda v: opts["cmv"][v],
                key="man_donor_CMV",
            )
            man_abo = m6.selectbox(t["lbl_donor_abo"], ["0", "A", "B", "AB"], key="man_donor_ABO")

            man_cd34 = st.number_input(t["lbl_cd34"], 0.5, 80.0, step=0.5, key="man_CD34")

            manual_payload = {
                "lang": lang,
                "recipient_age": recipient_age,
                "recipient_gender": recipient_gender,
                "recipient_ABO": recipient_ABO,
                "recipient_rh": recipient_rh,
                "recipient_CMV": recipient_CMV,
                "recipient_body_mass": recipient_body_mass,
                "disease": disease,
                "disease_group": disease_group,
                "donor_ABO": man_abo,
                "donor_age_below_35": man_age35,
                "donor_CMV": man_cmv,
                "stem_cell_source": man_source,
                "HLA_match": man_hla_match,
                "HLA_mismatch": man_hla_mismatch,
                "CD34_x1e6_per_kg": man_cd34,
            }

            base_comparable = {
                k: v
                for k, v in base_patient_payload.items()
                if k not in ("case_id", "ground_truth_agvhd")
            }
            if manual_payload == base_comparable:
                man_result = {
                    "prob_agvhd": curr_assess["prob_agvhd"],
                    "clinical_status": curr_assess["clinical_status"],
                    "shap_explanation": base_shap,
                }
            else:
                try:
                    man_result = cached_predict_manual(
                        json.dumps(manual_payload, sort_keys=True)
                    )
                except Exception as exc:
                    st.error(f"Error: {exc}")
                    st.stop()

            man_prob = man_result["prob_agvhd"]
            man_shap = man_result["shap_explanation"]
            delta_manual = man_prob - prob_eich
            man_pill_html = t["status_pills"].get(man_result["clinical_status"], "")
            delta_color_hex = "#15803D" if delta_manual <= 0 else "#B91C1C"

            st.markdown(
                f"""
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:14px; margin-top:10px;">
                    <div style="font-size:0.82rem; color:#475569; margin-bottom:4px;">{t['sim_man_impact_hdr']}</div>
                    <div style="font-size:1.55rem; font-weight:800; color:#0F172A; margin-bottom:6px;">
                        {prob_eich * 100:.1f}% → <span style="color:{delta_color_hex};">{man_prob * 100:.1f}%</span>
                        <span style="font-size:0.95rem; font-weight:700; color:{delta_color_hex};">({delta_manual * 100:+.1f} pts)</span>
                    </div>
                    {man_pill_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sim_right:
            fig_comp = build_comparative_shap_chart(base_shap, man_shap, prob_eich, man_prob, t=t)
            st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})

    # C. AUDITORÍA DE SOPORTE EMPÍRICO (RECEPTOR ACTUAL VS. DONANTE SIMULADO)
    with st.container(border=True):
        st.markdown(t["emp_title"])
        st.caption(t["emp_cap"])

        ec1, ec2, ec3 = st.columns([1, 1, 1.1])
        with ec1:
            emp_rec_pct = st.slider(
                t["emp_rec_slider"],
                min_value=50,
                max_value=98,
                value=75,
                step=1,
                key="emp_rec_slider",
            )
        with ec2:
            emp_don_pct = st.slider(
                t["emp_don_slider"],
                min_value=50,
                max_value=98,
                value=75,
                step=1,
                key="emp_don_slider",
            )
        with ec3:
            st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
            sync_tab1_feats = st.checkbox(
                t["emp_sync_toggle"],
                value=False,
                key="emp_sync_tab1_feats",
            )

        emp_rec_feats = (
            tuple(sorted(st.session_state.get("sim_selected_rec_feats") or RECIPIENT_FEATURE_KEYS))
            if sync_tab1_feats
            else ()
        )
        support_payload = {
            **manual_payload,
            "case_id": base_patient_payload["case_id"],
        }

        try:
            emp_data = cached_empirical_support(
                json.dumps(support_payload, sort_keys=True),
                min_recipient_sim=emp_rec_pct / 100.0,
                min_donor_sim=emp_don_pct / 100.0,
                selected_features=emp_rec_feats,
            )
        except Exception as exc:
            st.warning(t["emp_err"].format(exc=exc))
            emp_data = None

        if emp_data:
            lvl = emp_data["support_level"]
            n_q = emp_data["total_in_quadrant"]
            if lvl == "none":
                st.error(
                    t["emp_alert_none"].format(
                        r_cut=emp_data["min_recipient_sim_pct"],
                        d_cut=emp_data["min_donor_sim_pct"],
                    )
                )
            elif lvl == "low":
                st.warning(
                    t["emp_alert_low"].format(
                        n=n_q,
                        n_no=emp_data["no_agvhd_count"],
                        n_yes=emp_data["yes_agvhd_count"],
                    )
                )
            else:
                st.info(
                    t["emp_alert_ok"].format(
                        n=n_q,
                        n_no=emp_data["no_agvhd_count"],
                        pct_no=emp_data["no_agvhd_pct"],
                        n_yes=emp_data["yes_agvhd_count"],
                        pct_yes=emp_data["yes_agvhd_pct"],
                        r_cut=emp_data["min_recipient_sim_pct"],
                        d_cut=emp_data["min_donor_sim_pct"],
                    )
                )

            emp_left, emp_right = st.columns([1.55, 1], gap="medium")
            with emp_left:
                fig_emp = build_empirical_support_chart(emp_data, t=t)
                st.plotly_chart(fig_emp, use_container_width=True, config={"displayModeBar": False})

            with emp_right:
                st.markdown(t["emp_list_title"])
                sup_cases = emp_data.get("supported_cases", [])
                if not sup_cases:
                    st.caption(t["emp_list_empty"])
                    closest = emp_data.get("closest_overall")
                    if closest:
                        out_str = t["emp_out_no"] if closest["outcome"] == 0 else t["emp_out_yes"]
                        st.markdown(
                            t["emp_closest_lbl"].format(
                                cid=closest["case_id"],
                                r_sim=closest["recipient_similarity_pct"],
                                d_sim=closest["donor_similarity_pct"],
                                out=out_str,
                            )
                        )
                else:
                    cards_html = ""
                    for item in sup_cases[:5]:
                        badge_bg = "#DCFCE7" if item["outcome"] == 0 else "#FEE2E2"
                        badge_fg = "#166534" if item["outcome"] == 0 else "#991B1B"
                        out_str = t["emp_out_no"] if item["outcome"] == 0 else t["emp_out_yes"]
                        cards_html += (
                            f"<div class='neighbor-row'>"
                            f"<b>{item['case_id']}</b> "
                            f"<span style='background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px;font-size:0.75rem;font-weight:700;'>{out_str}</span><br>"
                            f"<span style='color:#0369A1;font-weight:600;font-size:0.80rem;'>"
                            f"{t['rec_lbl']}: {item['recipient_similarity_pct']:.1f}% · {t['don_lbl']}: {item['donor_similarity_pct']:.1f}%"
                            f"</span><br>"
                            f"<span style='color:#475569;'>{item['recipient_summary']}</span><br>"
                            f"<span style='color:#0F172A;'>{item['donor_summary']}</span>"
                            f"</div>"
                        )
                    st.markdown(
                        f"<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px 14px;'>{cards_html}</div>",
                        unsafe_allow_html=True,
                    )
# ==============================================================================
# PESTAÑA 3: COPILOTO CONVERSACIONAL Y AGENTE DE ADJUDICACIÓN EN ZONA GRIS
# ==============================================================================
with tab_agent:
    if "agent_chats" not in st.session_state:
        st.session_state["agent_chats"] = {}
    if "agent_gz_reports" not in st.session_state:
        st.session_state["agent_gz_reports"] = {}

    chat_bucket_key = f"{selected_id}_{lang}"
    patient_chats = st.session_state["agent_chats"].setdefault(chat_bucket_key, [])
    display_cid = t["custom_case_opt"] if selected_id == custom_sentinel else selected_id

    st.markdown(
        f"""
        <div style="background:#FFFBEB; border:1px solid #FCD34D; border-left:4px solid #D97706;
                    border-radius:10px; padding:12px 16px; margin-bottom:14px; color:#78350F; font-size:0.86rem; line-height:1.45;">
            <div style="font-weight:700; color:#92400E; margin-bottom:4px;">{t['agent_disclaimer_title']}</div>
            {t['agent_disclaimer_body']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Bloque A: Agente de Adjudicación en Zona Gris
    with st.container(border=True):
        gz_l, gz_r = st.columns([2.3, 1])
        with gz_l:
            st.markdown(t["gz_title"])
            if curr_assess["clinical_status"] == "UNCERTAIN_ABSTAIN":
                st.caption(t["gz_cap_uncertain"].format(cid=display_cid, prob=prob_eich * 100.0))
            else:
                st.caption(
                    t["gz_cap_other"].format(
                        cid=display_cid,
                        status=curr_assess["clinical_status"],
                        prob=prob_eich * 100.0,
                    )
                )
        with gz_r:
            btn_type = "primary" if curr_assess["clinical_status"] == "UNCERTAIN_ABSTAIN" else "secondary"
            run_gz = st.button(
                t["btn_gz"],
                type=btn_type,
                use_container_width=True,
            )

        if run_gz:
            with st.spinner(t["gz_spinner"]):
                try:
                    r_gz = requests.post(
                        f"{API_URL}/agent/consult",
                        json={
                            "patient": base_patient_payload,
                            "mode": "gray_zone_adjudication",
                            "provider": st.session_state.get("llm_provider", "gemma"),
                            "api_key": st.session_state.get("llm_api_key") or None,
                            "lang": lang,
                        },
                        timeout=90,
                    )
                    if r_gz.status_code != 200:
                        st.error(r_gz.json().get("detail", r_gz.text))
                    else:
                        st.session_state["agent_gz_reports"][chat_bucket_key] = r_gz.json()
                except Exception as exc:
                    st.error(f"Error: {exc}")

        gz_report = st.session_state["agent_gz_reports"].get(chat_bucket_key)
        if gz_report:
            st.markdown("---")
            st.markdown(gz_report["reply"])
            with st.expander(
                t["tools_audit"].format(
                    n=len(gz_report["tools_executed"]),
                    prov=gz_report["provider"],
                    mdl=gz_report["model"],
                )
            ):
                st.json(gz_report["tools_executed"])

    # Bloque B: Copiloto Conversacional Clínico
    with st.container(border=True):
        c_head_l, c_head_r = st.columns([2.6, 1])
        with c_head_l:
            st.markdown(t["chat_title"])
            st.caption(t["chat_cap"])
        with c_head_r:
            if st.button(t["btn_clear_chat"], use_container_width=True):
                st.session_state["agent_chats"][chat_bucket_key] = []
                st.rerun()

        q_cols = st.columns(3)
        quick_prompt = None
        if q_cols[0].button(t["q1_btn"], use_container_width=True):
            quick_prompt = t["q1_prompt"]
        if q_cols[1].button(t["q2_btn"], use_container_width=True):
            quick_prompt = t["q2_prompt"]
        if q_cols[2].button(t["q3_btn"], use_container_width=True):
            quick_prompt = t["q3_prompt"]

        for msg in patient_chats:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tools"):
                    with st.expander(t["tools_used"].format(n=len(msg["tools"]))):
                        st.json(msg["tools"])

        user_input = st.chat_input(t["chat_placeholder"])
        prompt_to_send = quick_prompt or user_input

        if prompt_to_send:
            patient_chats.append({"role": "user", "content": prompt_to_send})
            with st.chat_message("user"):
                st.markdown(prompt_to_send)

            with st.chat_message("assistant"):
                with st.spinner(t["chat_spinner"]):
                    try:
                        r_chat = requests.post(
                            f"{API_URL}/agent/consult",
                            json={
                                "patient": base_patient_payload,
                                "message": prompt_to_send,
                                "chat_history": [
                                    {"role": m["role"], "content": m["content"]}
                                    for m in patient_chats[:-1]
                                ],
                                "mode": "chat",
                                "provider": st.session_state.get("llm_provider", "gemma"),
                                "api_key": st.session_state.get("llm_api_key") or None,
                                "lang": lang,
                            },
                            timeout=90,
                        )
                        if r_chat.status_code != 200:
                            err_msg = r_chat.json().get("detail", r_chat.text)
                            st.error(err_msg)
                        else:
                            ans = r_chat.json()
                            st.markdown(ans["reply"])
                            if ans.get("tools_executed"):
                                with st.expander(t["tools_used"].format(n=len(ans["tools_executed"]))):
                                    st.json(ans["tools_executed"])
                            patient_chats.append({
                                "role": "assistant",
                                "content": ans["reply"],
                                "tools": ans.get("tools_executed", []),
                            })
                    except Exception as exc:
                        st.error(f"Error: {exc}")