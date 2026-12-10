---
title: PREXIT-aGvHD
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# 🧬 PREXIT-aGvHD
**Pre-transplant Risk, Explainability & Intervention Tuning for aGvHD**

Sistema de apoyo a la decisión clínica (CDSS) para la estratificación pre-trasplante del riesgo de Enfermedad Injerto Contra Huésped aguda (grados II–IV) y la optimización accionable de parámetros del donante e injerto en trasplante alogénico pediátrico (allo-HSCT).

Extiende el marco de *Transfer Learning* multi-entrada presentado en Gibert-Garcia et al. (*PeerJ Computer Science*, 2026) incorporando tres garantías clave para entornos clínicos con escasez de datos:

1. **Transfer Learning con Restricciones de Monotonicidad:** Regularización basada en gradientes que alinea las predicciones con la evidencia hematológica (compatibilidad HLA, fuente del injerto, edad del donante y serología CMV).
2. **Incertidumbre Conformal Condicional por Clase (Mondrian CP):** Garantías de cobertura válidas en muestras finitas ($1 - \alpha$) que particionan el riesgo en *Bajo Riesgo Certificado* $\{0\}$, *Alto Riesgo Certificado* $\{1\}$ y *Zona de Abstención* $\{0, 1\}$.
3. **Contrafactuales Conformales Accionables:** Búsqueda combinatoria sobre atributos modificables del donante/injerto (manteniendo inmutables los datos del receptor) que identifica las intervenciones mínimas necesarias para alcanzar $\{0\}$.

---

## Arquitectura del Sistema

```text
[Streamlit + Plotly UI (:7860)]
         │  HTTP / JSON
         ▼
[FastAPI + Pydantic (:8000)]
         │
         ├──► ConformalAGvHDPredictor (ONNX Runtime + Mondrian CP)
         └──► ConformalDonorCounterfactuals (Optimización sobre donantes candidatos)