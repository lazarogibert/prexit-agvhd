# Manual de Usuario — PREXIT-aGvHD

**PREXIT-aGvHD** (*Pre-transplant Risk, Explainability & Intervention Tuning*) es un Sistema de Apoyo a la Decisión Clínica (CDSS) diseñado para estimar el riesgo pretrasplante de **Enfermedad Injerto contra Huésped aguda (EICHa / aGvHD, grados II–IV)** en trasplante alogénico de progenitores hematopoyéticos (allo-HSCT).

La herramienta integra inferencia mediante redes neuronales multi-entrada con aprendizaje por transferencia (`ONNX Runtime`), **cuantificación de incertidumbre mediante predicción conformal asimétrica**, explicabilidad accionable (**SHAP**, contrafactuales de donante y casos históricos similares) y un **Agente Clínico de Adjudicación en Zona Gris** asistido por modelos de lenguaje (LLM).

> **Aviso Clínico y de Uso:** PREXIT-aGvHD es un prototipo de investigación y validación académica. Sus estimaciones, explicaciones e informes del copiloto tienen fines informativos y de soporte a la reflexión clínica; **no constituyen un diagnóstico médico ni sustituyen el criterio del equipo de hematología**.

---

## 1. Acceso a la aplicación

* **Demo interactiva en línea:** [https://huggingface.co/spaces/lgibert/PREXIT-aGvHD](https://huggingface.co/spaces/lgibert/PREXIT-aGvHD)
* **Navegadores compatibles:** Google Chrome, Microsoft Edge, Firefox o Safari (se recomienda resolución mínima de `1280 × 720` para visualizar los gráficos interactivos sin desplazamiento horizontal).
* **Nota sobre inicio en frío:** Si la instancia pública no ha recibido visitas durante las últimas 48 horas, el servidor puede tardar entre 20 y 40 segundos en reactivarse automáticamente al abrir el enlace.

![Vista general de la interfaz principal de PREXIT-aGvHD](images/01_vista_general.png)
*Figura 1. Pantalla principal de PREXIT-aGvHD mostrando el panel lateral de configuración y el área de análisis clínico.*

---

## 2. Panel lateral de control

La barra lateral izquierda centraliza la selección del idioma, el caso clínico en evaluación y los parámetros de simulación y auditoría:

1. **Idioma / Language:** Permite alternar en tiempo real entre **Español** e **English** actualizando todas las etiquetas, gráficos y mensajes clínicos.
2. **Caso Clínico Activo (`Paciente de prueba`):** Desplegable para seleccionar un paciente de la cohorte de prueba (por ejemplo, `BMTCH-TEST-01` o `BMTCH-TEST-06`).
3. **Indicador de Desenlace Real:** Etiqueta informativa visible únicamente en modo de validación retrospectiva que muestra el desenlace observado del paciente seleccionado (por ejemplo, *Desarrolló EICH (II–IV)* o *Sin EICH (II–IV)*) para contrastar el desempeño del sistema.
4. **Estrategias de donante a evaluar:** Control deslizante que define cuántas configuraciones alternativas de donante (escenarios contrafactuales) generará y comparará el simulador en la segunda pestaña.
5. **Configuración Agente LLM (Gratis):** Panel desplegable para elegir el proveedor de modelo de lenguaje (por ejemplo, *Groq — Llama 3.3 70B* o *Google AI Studio — Gemini 2.5 Flash*). Si el entorno ya dispone de una clave configurada por el administrador, el campo **API Key** puede dejarse vacío; opcionalmente, el usuario puede ingresar una clave propia (`gsk_...`, `AIza...`, `hf_...`).
6. **Auditoría Técnica del Modelo:** Sección desplegable con las especificaciones de transparencia algorítmica: arquitectura de transferencia multi-entrada, calibración conformal y metadatos del modelo en producción.

![Detalle del panel lateral de control](images/02_panel_lateral.png)
*Figura 2. Controles del panel lateral: selector bilingüe, paciente activo, parámetro de estrategias de donante, configuración LLM y auditoría técnica.*

---

## 3. Flujo de trabajo paso a paso

La pantalla principal organiza el análisis clínico en tres pestañas complementarias diseñadas para pasar de la **estratificación del riesgo** a la **optimización del donante** y, cuando existe incertidumbre, a la **adjudicación clínica asistida**.

### 3.1. Pestaña 1: Evaluación de Riesgo y Explicabilidad

Esta vista presenta la evaluación basal del paciente seleccionado junto con la evidencia local e histórica que sustenta la predicción:

* **Indicador de Riesgo y Clasificación Conformal:** Muestra la probabilidad calibrada de desarrollar EICH aguda (II–IV) junto a una etiqueta de decisión generada mediante predicción conformal asimétrica:
  * **Bajo Riesgo (Verde):** Alta confianza estadística de ausencia de EICH II–IV.
  * **Zona Gris / Incertidumbre (Amarillo):** La evidencia del modelo no alcanza el umbral de certeza requerido para emitir una recomendación automática segura; se recomienda revisar los casos vecinos y consultar el módulo de adjudicación en la Pestaña 3.
  * **Alto Riesgo (Rojo):** Alta probabilidad de EICH II–IV; sugiere evaluar estrategias alternativas de donante o medidas profilácticas reforzadas.
* **Gráfico de Umbrales (*Bullet Chart*):** Ubica visualmente el riesgo estimado del paciente respecto a los umbrales de decisión conformal.
* **Explicabilidad Local (SHAP):** Gráfico de barras que cuantifica cuánto contribuye cada variable clínica del paciente y del donante actual a **aumentar** o **disminuir** el riesgo basal. Al pasar el cursor sobre cada barra se visualiza el valor exacto de la variable y su impacto marginal.
* **Casos Históricos Similares (*Nearest Neighbors*):** Panel comparativo que recupera los pacientes más cercanos en el espacio clínico latente, agrupados según su desenlace real (tarjetas verdes para pacientes sin EICH II–IV y tarjetas rojas para pacientes que sí desarrollaron el evento) para ofrecer anclaje basado en casos previos.

![Pestaña 1: Evaluación de riesgo conformal, SHAP y casos vecinos](images/03_tab1_riesgo_shap.png)
*Figura 3. Evaluación de riesgo pretrasplante con clasificación conformal, gráfico SHAP local y comparación con pacientes históricos similares.*

---
### 3.2. Análisis de Similitud de Pacientes (Casos Históricos)

Este módulo complementa la predicción estadística y la explicabilidad por variables (SHAP) mediante **razonamiento basado en casos (*Case-Based Reasoning*)**: recupera de la cohorte de referencia a los pacientes con el perfil clínico pretrasplante más cercano al del paciente evaluado.

* **Comparación estratificada por desenlace real:** Para facilitar la lectura clínica rápida, los casos históricos recuperados se presentan en dos paneles paralelos:
  * **Pacientes similares sin EICH (II–IV) *(tarjeta verde)*:** Muestra los perfiles históricos más cercanos que evolucionaron sin desarrollar EICH aguda clínicamente significativa.
  * **Pacientes similares que desarrollaron EICH (II–IV) *(tarjeta roja)*:** Reúne los casos análogos que sí presentaron el evento postrasplante.
* **Detalle de cada caso vecino:** Cada fila identifica al paciente histórico junto con su grado de similitud y sus atributos clínicos relevantes, permitiendo contrastar directamente qué coincidencias o diferencias puntuales (por ejemplo, compatibilidad HLA, edad o régimen de acondicionamiento) distinguen a quienes desarrollaron la complicación de quienes no.
* **Interpretación clínica y valor en Zona Gris:**
  * Cuando existe **concordancia clara** (alta similitud concentrada en una sola tarjeta), el módulo refuerza la confianza en la estimación de riesgo basal.
  * Cuando el paciente cae en **Zona Gris (incertidumbre conformal)** o presenta vecinos cercanos en ambos grupos, esta vista visibiliza la ambigüedad inherente al caso y aporta evidencia empírica directa antes de pasar al simulador de donantes o al Agente de Adjudicación.

![Análisis de similitud de pacientes y casos históricos comparativos](images/04_similitud_pacientes.png)
*Figura 4. Comparación del paciente activo frente a los casos históricos más similares, agrupados según ausencia (panel verde) o presencia (panel rojo) de EICH aguda grados II–IV.*

### 3.3. Pestaña 2: Simulador de Estrategias de Donante (Contrafactuales)

Permite explorar escenarios *what-if* modificando atributos accionables vinculados a la selección del donante (manteniendo fijas las características inmutables del receptor):

1. Ajuste el número de escenarios desde el control deslizante **Estrategias de donante a evaluar** en la barra lateral.
2. Analice el **gráfico *Dumbbell***: cada línea conecta el riesgo basal del paciente con el riesgo proyectado bajo una estrategia alternativa de donante, indicando la magnitud de la reducción (o variación) esperada y si el cambio logra desplazar al paciente fuera de la zona de alto riesgo o de la Zona Gris.
3. Inspeccione el **análisis SHAP comparativo** para identificar exactamente qué cambio específico en la compatibilidad o perfil del donante explica la mejora en el pronóstico.

![Pestaña 2: Simulador contrafactual de donantes y gráfico Dumbbell](images/05_tab2_simulador_donantes.png)
*Figura 5. Comparación de estrategias alternativas de donante mediante gráfico Dumbbell y contraste de contribuciones SHAP.*

---

### 3.4. Pestaña 3: Copiloto Clínico y Adjudicación en Zona Gris

Este módulo asiste la interpretación integrada del caso, especialmente cuando la clasificación conformal señala **Zona Gris (incertidumbre)**:

1. Verifique en la barra lateral (**Configuración Agente LLM**) que el proveedor deseado esté seleccionado.
2. Ejecute el análisis de adjudicación o formule consultas específicas sobre el caso activo.
3. El agente sintetiza automáticamente:
   * El perfil del paciente y la clasificación conformal obtenida.
   * Los factores de riesgo y protección dominantes según SHAP.
   * La distribución de desenlaces en los casos históricos vecinos.
   * Una síntesis estructurada de argumentos a favor y en contra de escalar la profilaxis o priorizar una estrategia alternativa de donante.

![Pestaña 3: Dictamen del Agente de Adjudicación en Zona Gris](images/06_tab3_copiloto_zona_gris.png)
*Figura 6. Informe estructurado del Copiloto Clínico integrando evidencia SHAP, incertidumbre conformal y casos históricos.*

---

## 4. Resolución de problemas frecuentes

| Situación | Causa habitual | Acción recomendada |
| :--- | :--- | :--- |
| La página tarda en cargar al abrir el enlace | El contenedor gratuito entra en reposo tras inactividad | Aguardar 30 segundos y recargar la pestaña (`F5`). |
| El Copiloto Clínico devuelve un error de autenticación o cuota | Límite de solicitudes alcanzado en el proveedor gratuito o clave faltante | Cambiar de proveedor en **Configuración Agente LLM** (por ejemplo, alternar entre Groq y Google AI Studio) o ingresar una API Key gratuita propia. |
| Los gráficos aparecen recortados en pantallas pequeñas | Zoom del navegador superior al 100 % o barra lateral abierta en resoluciones bajas | Colapsar temporalmente el panel lateral desde el botón `«` superior izquierdo o restablecer el zoom (`Ctrl + 0`). |
| Se requiere verificar las versiones del modelo y los criterios de calibración | Auditoría técnica o revisión clínica | Desplegar **Auditoría Técnica del Modelo** en la parte inferior de la barra lateral. |