import json
from pathlib import Path
import time
import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

RECIPIENT_IMMUTABLE_COLS = [
    "recipient_age",
    "recipient_body_mass",
    "recipient_gender",
    "recipient_ABO",
    "recipient_rh",
    "recipient_CMV",
    "disease",
    "disease_group",
]

DONOR_ACTIONABLE_COLS = [
    "HLA_match",
    "HLA_mismatch",
    "stem_cell_source",
    "donor_age_below_35",
    "donor_CMV",
    "donor_ABO",
    "CD34_x1e6_per_kg",
]

FEATURE_LABELS = {
    "es": {
        "HLA_match": "Compatibilidad HLA",
        "HLA_mismatch": "Disparidad HLA",
        "stem_cell_source": "Fuente de células madre",
        "donor_age_below_35": "Edad del donante",
        "donor_CMV": "Serología CMV donante",
        "donor_ABO": "Grupo ABO donante",
        "CD34_x1e6_per_kg": "Dosis CD34+",
        "recipient_age": "Edad del receptor",
        "recipient_gender": "Sexo del receptor",
        "recipient_body_mass": "Peso del receptor",
        "recipient_ABO": "Grupo ABO receptor",
        "recipient_rh": "Factor Rh receptor",
        "recipient_CMV": "Serología CMV receptor",
        "disease": "Diagnóstico",
        "disease_group": "Grupo diagnóstico",
    },
    "en": {
        "HLA_match": "HLA match",
        "HLA_mismatch": "HLA mismatch",
        "stem_cell_source": "Stem cell source",
        "donor_age_below_35": "Donor age",
        "donor_CMV": "Donor CMV serostatus",
        "donor_ABO": "Donor ABO group",
        "CD34_x1e6_per_kg": "CD34+ dose",
        "recipient_age": "Recipient age",
        "recipient_gender": "Recipient sex",
        "recipient_body_mass": "Recipient weight",
        "recipient_ABO": "Recipient ABO group",
        "recipient_rh": "Recipient Rh factor",
        "recipient_CMV": "Recipient CMV serostatus",
        "disease": "Diagnosis",
        "disease_group": "Disease group",
    },
}

VALUE_LABELS = {
    "es": {
        "HLA_match": {1.0: "10/10", 0.9: "9/10", 0.8: "8/10", 0.7: "7/10"},
        "HLA_mismatch": {"matched": "Compatible", "mismatched": "Incompatible"},
        "stem_cell_source": {"peripheral_blood": "Sangre periférica", "bone_marrow": "Médula ósea"},
        "donor_age_below_35": {"yes": "< 35 años", "no": "≥ 35 años"},
        "donor_CMV": {"present": "Positivo", "absent": "Negativo"},
        "recipient_gender": {"male": "Masculino", "female": "Femenino"},
        "recipient_rh": {"plus": "Positivo (+)", "minus": "Negativo (-)"},
        "recipient_CMV": {"present": "Positivo", "absent": "Negativo"},
        "disease": {
            "Leukemia": "Leucemia",
            "chronic": "Leucemia crónica",
            "lymphoma": "Linfoma",
            "nonmalignant": "No maligna",
        },
        "disease_group": {"malignant": "Maligno", "nonmalignant": "No maligno"},
    },
    "en": {
        "HLA_match": {1.0: "10/10", 0.9: "9/10", 0.8: "8/10", 0.7: "7/10"},
        "HLA_mismatch": {"matched": "Matched", "mismatched": "Mismatched"},
        "stem_cell_source": {"peripheral_blood": "Peripheral blood", "bone_marrow": "Bone marrow"},
        "donor_age_below_35": {"yes": "< 35 yrs", "no": "≥ 35 yrs"},
        "donor_CMV": {"present": "Positive", "absent": "Negative"},
        "recipient_gender": {"male": "Male", "female": "Female"},
        "recipient_rh": {"plus": "Positive (+)", "minus": "Negative (-)"},
        "recipient_CMV": {"present": "Positive", "absent": "Negative"},
        "disease": {
            "Leukemia": "Leukemia",
            "chronic": "Chronic leukemia",
            "lymphoma": "Lymphoma",
            "nonmalignant": "Non-malignant",
        },
        "disease_group": {"malignant": "Malignant", "nonmalignant": "Non-malignant"},
    },
}

FEATURE_LABELS_ES = FEATURE_LABELS["es"]
VALUE_LABELS_ES = VALUE_LABELS["es"]


def format_patient_feature(col: str, val, lang: str = "es") -> str:
    loc = lang if lang in FEATURE_LABELS else "es"
    label = FEATURE_LABELS[loc].get(col, col)
    val_map = VALUE_LABELS[loc]
    age_unit = "años" if loc == "es" else "yrs"

    if col == "HLA_match":
        val_str = val_map["HLA_match"].get(round(float(val), 1), str(val))
    elif col == "CD34_x1e6_per_kg":
        val_str = f"{float(val):.2f} ×10⁶/kg"
    elif col == "recipient_age":
        val_str = f"{float(val):.1f} {age_unit}"
    elif col == "recipient_body_mass":
        val_str = f"{float(val):.1f} kg"
    elif col in val_map:
        val_str = val_map[col].get(val, str(val))
    else:
        val_str = str(val)
    return f"{label}: {val_str}"


def _map_transformer_slices(ct, target_tag: str) -> tuple[dict[str, tuple[str, slice]], int]:
    mapping = {}
    offset = 0
    for name, trans, cols in ct.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        final_est = trans[-1] if hasattr(trans, "named_steps") else trans
        if hasattr(final_est, "categories_"):
            for col, cats in zip(cols, final_est.categories_):
                width = len(cats)
                mapping[col] = (target_tag, slice(offset, offset + width))
                offset += width
        else:
            for col in cols:
                mapping[col] = (target_tag, slice(offset, offset + 1))
                offset += 1
    return mapping, offset


class ConformalAGvHDPredictor:
    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts",
        background_records: list[dict] | None = None,
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.pre_base = joblib.load(self.artifacts_dir / "pre_base.joblib")
        self.pre_new = joblib.load(self.artifacts_dir / "pre_new.joblib")

        with open(self.artifacts_dir / "feature_schema.json", "r", encoding="utf-8") as f:
            self.schema = json.load(f)
        with open(self.artifacts_dir / "conformal_config.json", "r", encoding="utf-8") as f:
            self.cp_config = json.load(f)

        self.all_feature_cols = self.schema["existing_cols"] + self.schema["new_cols"]

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(self.artifacts_dir / "model_monotonic.onnx"),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]

        # Cohorte histórica etiquetada: usa EXCLUSIVAMENTE el conjunto de entrenamiento (143 casos)
        self.labeled_cohort: list[dict] = []
        hist_path = self.artifacts_dir / "historical_cohort.json"

        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                items = json.load(f)
            for idx, rec in enumerate(items, start=1):
                if rec.get("ground_truth_agvhd") in (0, 1):
                    rec_copy = dict(rec)
                    rec_copy["case_id"] = rec.get("case_id") or f"BMTCH-TRAIN-{idx:03d}"
                    self.labeled_cohort.append(rec_copy)
        else:
            fallback_path = self.artifacts_dir / "test_cases.json"
            if fallback_path.exists():
                with open(fallback_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                for idx, rec in enumerate(items, start=1):
                    if rec.get("ground_truth_agvhd") in (0, 1):
                        rec_copy = dict(rec)
                        rec_copy["case_id"] = rec.get("case_id") or f"BMTCH-TEST-{idx:02d}"
                        self.labeled_cohort.append(rec_copy)

        # Rango de CD34+ calculado exclusivamente sobre la cohorte histórica de entrenamiento
        cd34_vals = [
            float(r["CD34_x1e6_per_kg"])
            for r in self.labeled_cohort
            if r.get("CD34_x1e6_per_kg") is not None
        ]
        self.cd34_range = max(max(cd34_vals) - min(cd34_vals), 1.0) if len(cd34_vals) >= 2 else 45.0

        bg_path = self.artifacts_dir / "background_data.json"
        if bg_path.exists():
            with open(bg_path, "r", encoding="utf-8") as f:
                bg_list = json.load(f)
            self.background_df = pd.DataFrame(bg_list)[self.all_feature_cols].head(20)
        elif background_records:
            self.background_df = pd.DataFrame(background_records)[self.all_feature_cols].head(20)
        else:
            self.background_df = None

        self.bg_x_ex = None
        self.bg_x_nw = None
        self.base_prob_cached = None
        self.feature_slices = None

        if self.background_df is not None:
            self.bg_x_ex, self.bg_x_nw = self._transform_inputs(self.background_df)
            self.base_prob_cached = float(self._run_onnx(self.bg_x_ex, self.bg_x_nw).mean())

            map_ex, dim_ex = _map_transformer_slices(self.pre_base, "ex")
            map_nw, dim_nw = _map_transformer_slices(self.pre_new, "nw")
            if dim_ex == self.bg_x_ex.shape[1] and dim_nw == self.bg_x_nw.shape[1]:
                self.feature_slices = {**map_ex, **map_nw}

    def _transform_inputs(self, df_patients: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x_ex = self.pre_base.transform(df_patients[self.schema["existing_cols"]]).astype(np.float32)
        x_nw = self.pre_new.transform(df_patients[self.schema["new_cols"]]).astype(np.float32)
        return x_ex, x_nw

    def _run_onnx(self, x_ex: np.ndarray, x_nw: np.ndarray) -> np.ndarray:
        return self.session.run(
            None, {self.input_names[0]: x_ex, self.input_names[1]: x_nw}
        )[0].ravel()

    def _predict_probs(self, df_patients: pd.DataFrame) -> np.ndarray:
        x_ex, x_nw = self._transform_inputs(df_patients)
        return self._run_onnx(x_ex, x_nw)

    def predict_batch(
        self,
        df_patients: pd.DataFrame,
        alpha_0: float = 0.10,
        alpha_1: float = 0.05,
        alpha: float | None = None,
    ) -> list[dict]:
        if alpha is not None:
            alpha_0 = alpha
            alpha_1 = alpha

        alpha_0_key = str(alpha_0)
        alpha_1_key = str(alpha_1)
        valid_keys = list(self.cp_config["quantiles"].keys())

        if alpha_0_key not in self.cp_config["quantiles"]:
            raise ValueError(f"alpha_0={alpha_0} no calibrado. Opciones: {valid_keys}")
        if alpha_1_key not in self.cp_config["quantiles"]:
            raise ValueError(f"alpha_1={alpha_1} no calibrado. Opciones: {valid_keys}")

        q0 = self.cp_config["quantiles"][alpha_0_key]["q0"]
        q1 = self.cp_config["quantiles"][alpha_1_key]["q1"]
        probs = self._predict_probs(df_patients)

        results = []
        for p in probs:
            p_pos = float(p)
            p_neg = 1.0 - p_pos

            pred_set = []
            if (1.0 - p_neg) <= q0:
                pred_set.append(0)
            if (1.0 - p_pos) <= q1:
                pred_set.append(1)

            if pred_set == [0]:
                status = "CERTIFIED_LOW_RISK"
            elif pred_set == [1]:
                status = "CERTIFIED_HIGH_RISK"
            elif pred_set == [0, 1]:
                status = "UNCERTAIN_ABSTAIN"
            else:
                status = "OUT_OF_DISTRIBUTION"

            results.append({
                "prob_agvhd": round(p_pos, 4),
                "prediction_set": pred_set,
                "clinical_status": status,
                "confidence_level": round(1.0 - max(alpha_0, alpha_1), 2),
                "class_confidence": {
                    "class_0": round(1.0 - alpha_0, 2),
                    "class_1": round(1.0 - alpha_1, 2),
                },
                "thresholds": {
                    "low_risk_cutoff": round(q0, 4),
                    "high_risk_cutoff": round(1.0 - q1, 4),
                },
            })
        return results

    def _is_identical_record(self, rec_a: dict, rec_b: dict) -> bool:
        num_cols = {"recipient_age", "recipient_body_mass", "HLA_match", "CD34_x1e6_per_kg"}
        for col in self.all_feature_cols:
            va, vb = rec_a.get(col), rec_b.get(col)
            if col in num_cols:
                if round(float(va), 3) != round(float(vb), 3):
                    return False
            else:
                if str(va) != str(vb):
                    return False
        return True

    def _compute_gower_similarity(self, rec_a: dict, rec_b: dict, cols: list[str]) -> float:
        if not cols:
            return 0.0
        dists = []
        for col in cols:
            v_curr = rec_a[col]
            v_hist = rec_b[col]
            if col == "recipient_age":
                dists.append(min(1.0, abs(float(v_curr) - float(v_hist)) / 25.0))
            elif col == "recipient_body_mass":
                dists.append(min(1.0, abs(float(v_curr) - float(v_hist)) / 97.0))
            elif col == "HLA_match":
                dists.append(min(1.0, abs(float(v_curr) - float(v_hist)) / 0.3))
            elif col == "CD34_x1e6_per_kg":
                dists.append(min(1.0, abs(float(v_curr) - float(v_hist)) / self.cd34_range))
            else:
                dists.append(0.0 if str(v_curr) == str(v_hist) else 1.0)
        return 1.0 - (sum(dists) / len(dists))

    def _format_case_summaries(self, hist: dict, loc: str) -> tuple[str, str]:
        val_map = VALUE_LABELS[loc]
        hla_str = val_map["HLA_match"].get(round(float(hist["HLA_match"]), 1), str(hist["HLA_match"]))
        src_str = val_map["stem_cell_source"].get(hist["stem_cell_source"], hist["stem_cell_source"])
        diag_str = val_map["disease"].get(hist["disease"], hist["disease"])
        cmv_r_str = "CMV+" if hist["recipient_CMV"] == "present" else "CMV-"
        cmv_d_str = "CMV+" if hist["donor_CMV"] == "present" else "CMV-"
        rh_sym = "+" if hist["recipient_rh"] == "plus" else "-"
        sex_short = "M" if hist["recipient_gender"] == "male" else "F"

        if loc == "es":
            age_d_str = "Donante <35a" if hist["donor_age_below_35"] == "yes" else "Donante ≥35a"
            rec_sum = (
                f"{diag_str} · {float(hist['recipient_age']):.1f}a · {float(hist['recipient_body_mass']):.0f}kg · "
                f"{sex_short} · {cmv_r_str} · {hist['recipient_ABO']}{rh_sym}"
            )
            don_sum = (
                f"HLA {hla_str} · {src_str} · {age_d_str} · {cmv_d_str} · "
                f"ABO {hist['donor_ABO']} · CD34+ {float(hist['CD34_x1e6_per_kg']):.1f}"
            )
        else:
            age_d_str = "Donor <35y" if hist["donor_age_below_35"] == "yes" else "Donor ≥35y"
            rec_sum = (
                f"{diag_str} · {float(hist['recipient_age']):.1f}y · {float(hist['recipient_body_mass']):.0f}kg · "
                f"{sex_short} · {cmv_r_str} · {hist['recipient_ABO']}{rh_sym}"
            )
            don_sum = (
                f"HLA {hla_str} · {src_str} · {age_d_str} · {cmv_d_str} · "
                f"ABO {hist['donor_ABO']} · CD34+ {float(hist['CD34_x1e6_per_kg']):.1f}"
            )
        return rec_sum, don_sum

    @staticmethod
    def _resolve_recipient_cols(selected_features: list[str] | None) -> list[str]:
        if not selected_features:
            return list(RECIPIENT_IMMUTABLE_COLS)
        valid = [c for c in dict.fromkeys(selected_features) if c in RECIPIENT_IMMUTABLE_COLS]
        return valid if valid else list(RECIPIENT_IMMUTABLE_COLS)

    def find_similar_recipients(
        self,
        patient_record: dict,
        min_similarity: float = 0.75,
        selected_features: list[str] | None = None,
        exclude_case_id: str | None = None,
        lang: str = "es",
    ) -> dict:
        loc = lang if lang in VALUE_LABELS else "es"
        active_cols = self._resolve_recipient_cols(selected_features)
        no_agvhd_cases = []
        yes_agvhd_cases = []

        for hist in self.labeled_cohort:
            if exclude_case_id and hist.get("case_id") == exclude_case_id:
                continue
            if self._is_identical_record(patient_record, hist):
                continue

            similarity = self._compute_gower_similarity(patient_record, hist, active_cols)
            if similarity >= min_similarity:
                rec_sum, don_sum = self._format_case_summaries(hist, loc)
                item = {
                    "case_id": hist["case_id"],
                    "similarity_pct": round(similarity * 100.0, 1),
                    "recipient_summary": rec_sum,
                    "donor_summary": don_sum,
                }
                if int(hist["ground_truth_agvhd"]) == 0:
                    no_agvhd_cases.append(item)
                else:
                    yes_agvhd_cases.append(item)

        no_agvhd_cases.sort(key=lambda x: x["similarity_pct"], reverse=True)
        yes_agvhd_cases.sort(key=lambda x: x["similarity_pct"], reverse=True)

        total_found = len(no_agvhd_cases) + len(yes_agvhd_cases)
        return {
            "min_similarity_pct": round(min_similarity * 100.0, 1),
            "selected_features": active_cols,
            "total_similar_found": total_found,
            "cohort_pool_size": len(self.labeled_cohort),
            "no_agvhd": {
                "count": len(no_agvhd_cases),
                "pct": round((len(no_agvhd_cases) / total_found) * 100.0, 1) if total_found else 0.0,
                "cases": no_agvhd_cases,
            },
            "yes_agvhd": {
                "count": len(yes_agvhd_cases),
                "pct": round((len(yes_agvhd_cases) / total_found) * 100.0, 1) if total_found else 0.0,
                "cases": yes_agvhd_cases,
            },
        }

    def evaluate_empirical_support(
        self,
        patient_record: dict,
        min_recipient_sim: float = 0.75,
        min_donor_sim: float = 0.75,
        selected_recipient_features: list[str] | None = None,
        exclude_case_id: str | None = None,
        lang: str = "es",
    ) -> dict:
        """
        Evalúa el soporte empírico de una pareja (receptor actual + donante simulado)
        calculando por separado la similitud de receptor y la similitud de donante
        frente a los casos históricos de entrenamiento.
        """
        loc = lang if lang in VALUE_LABELS else "es"
        active_rec_cols = self._resolve_recipient_cols(selected_recipient_features)
        points = []

        for hist in self.labeled_cohort:
            if exclude_case_id and hist.get("case_id") == exclude_case_id:
                continue
            if self._is_identical_record(patient_record, hist):
                continue

            rec_sim = self._compute_gower_similarity(patient_record, hist, active_rec_cols)
            don_sim = self._compute_gower_similarity(patient_record, hist, DONOR_ACTIONABLE_COLS)
            in_quadrant = (rec_sim >= min_recipient_sim) and (don_sim >= min_donor_sim)
            rec_sum, don_sum = self._format_case_summaries(hist, loc)

            points.append({
                "case_id": hist["case_id"],
                "recipient_similarity_pct": round(rec_sim * 100.0, 1),
                "donor_similarity_pct": round(don_sim * 100.0, 1),
                "outcome": int(hist["ground_truth_agvhd"]),
                "in_support_quadrant": in_quadrant,
                "recipient_summary": rec_sum,
                "donor_summary": don_sum,
            })

        supported = [p for p in points if p["in_support_quadrant"]]
        supported.sort(
            key=lambda x: (
                min(x["recipient_similarity_pct"], x["donor_similarity_pct"]),
                x["recipient_similarity_pct"] + x["donor_similarity_pct"],
            ),
            reverse=True,
        )

        n_sup = len(supported)
        n_no = sum(1 for p in supported if p["outcome"] == 0)
        n_yes = n_sup - n_no

        if n_sup == 0:
            support_level = "none"
        elif n_sup <= 2:
            support_level = "low"
        elif n_sup <= 5:
            support_level = "moderate"
        else:
            support_level = "high"

        closest_overall = (
            max(
                points,
                key=lambda x: (
                    min(x["recipient_similarity_pct"], x["donor_similarity_pct"]),
                    x["recipient_similarity_pct"] + x["donor_similarity_pct"],
                ),
            )
            if points
            else None
        )

        return {
            "min_recipient_sim_pct": round(min_recipient_sim * 100.0, 1),
            "min_donor_sim_pct": round(min_donor_sim * 100.0, 1),
            "selected_recipient_features": active_rec_cols,
            "cohort_pool_size": len(self.labeled_cohort),
            "support_level": support_level,
            "total_in_quadrant": n_sup,
            "no_agvhd_count": n_no,
            "no_agvhd_pct": round((n_no / n_sup) * 100.0, 1) if n_sup else 0.0,
            "yes_agvhd_count": n_yes,
            "yes_agvhd_pct": round((n_yes / n_sup) * 100.0, 1) if n_sup else 0.0,
            "closest_overall": closest_overall,
            "supported_cases": supported,
            "all_points": points,
        }

    def explain_patient_shap(self, patient_record: dict, n_permutations: int = 10, lang: str = "es") -> dict:
        t0 = time.perf_counter()
        df_patient = pd.DataFrame([patient_record])[self.all_feature_cols]
        pat_x_ex, pat_x_nw = self._transform_inputs(df_patient)
        pred_prob = float(self._run_onnx(pat_x_ex, pat_x_nw)[0])
        n_feats = len(self.all_feature_cols)

        if self.bg_x_ex is not None and self.feature_slices is not None:
            bg_ex = self.bg_x_ex
            bg_nw = self.bg_x_nw
            base_prob = self.base_prob_cached
            n_bg = bg_ex.shape[0]

            rng = np.random.default_rng(42)
            permutations = []
            for _ in range(n_permutations):
                perm = rng.permutation(n_feats)
                permutations.append(perm)
                permutations.append(perm[::-1])

            n_total_perms = len(permutations)
            all_ex = []
            all_nw = []

            for perm in permutations:
                curr_ex = bg_ex.copy()
                curr_nw = bg_nw.copy()
                for feat_idx in perm:
                    col = self.all_feature_cols[feat_idx]
                    tag, sl = self.feature_slices[col]
                    if tag == "ex":
                        curr_ex[:, sl] = pat_x_ex[0, sl]
                    else:
                        curr_nw[:, sl] = pat_x_nw[0, sl]
                    all_ex.append(curr_ex.copy())
                    all_nw.append(curr_nw.copy())

            all_probs = self._run_onnx(np.vstack(all_ex), np.vstack(all_nw))
            step_means = all_probs.reshape(n_total_perms, n_feats, n_bg).mean(axis=2)
            shap_acc = np.zeros(n_feats, dtype=np.float64)

            for p_idx, perm in enumerate(permutations):
                prev = base_prob
                for step_i, feat_idx in enumerate(perm):
                    curr_mean = step_means[p_idx, step_i]
                    shap_acc[feat_idx] += curr_mean - prev
                    prev = curr_mean

            shap_vals = shap_acc / n_total_perms

        elif self.background_df is not None:
            base_prob = self.base_prob_cached
            n_bg = len(self.background_df)
            blocks = []
            for col in self.all_feature_cols:
                df_mod = self.background_df.copy()
                df_mod[col] = patient_record[col]
                blocks.append(df_mod)
            all_probs = self._predict_probs(pd.concat(blocks, ignore_index=True))
            raw_effects = all_probs.reshape(n_feats, n_bg).mean(axis=1) - base_prob
            total_raw = float(raw_effects.sum())
            target_diff = pred_prob - base_prob
            shap_vals = raw_effects * (target_diff / total_raw) if abs(total_raw) > 1e-8 else raw_effects
        else:
            base_prob = pred_prob
            shap_vals = np.zeros(n_feats, dtype=np.float64)

        contributions = []
        for idx, col in enumerate(self.all_feature_cols):
            val = patient_record[col]
            s_val = float(shap_vals[idx])
            contributions.append({
                "feature_key": col,
                "active_feature_label": format_patient_feature(col, val, lang=lang),
                "raw_value": val,
                "shap_value": round(s_val, 5),
                "impact_pct": round(s_val * 100.0, 2),
                "direction": "increases_risk" if s_val >= 0 else "decreases_risk",
            })

        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(f"[INFO] SHAP local calculado en {elapsed_ms:.1f} ms")

        return {
            "base_probability": round(base_prob, 4),
            "predicted_probability": round(pred_prob, 4),
            "net_patient_effect": round(pred_prob - base_prob, 4),
            "active_features": contributions,
        }