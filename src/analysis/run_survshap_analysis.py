import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit a public survival analysis model and optionally export SurvSHAP summaries.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", choices=("cox", "rsf"), default="rsf")
    parser.add_argument("--dpi-column", default="ViT3D_scratch")
    parser.add_argument("--feature-columns", nargs="*", default=None)
    return parser.parse_args()


def to_survival_target(df: pd.DataFrame) -> np.ndarray:
    return np.array(
        list(zip(df["event"].astype(bool).to_numpy(), df["time"].astype(float).to_numpy())),
        dtype=[("event", bool), ("time", float)],
    )


def infer_feature_columns(df: pd.DataFrame, dpi_column: str) -> list[str]:
    if dpi_column not in df.columns:
        raise ValueError(f"Missing DPI column: {dpi_column}")
    candidates = ["who_grade", "group", "idh", "mgmt", "eor", "kps", "age", "gender", dpi_column]
    return [col for col in candidates if col in df.columns]


def build_model(model_name: str) -> Any:
    try:
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.linear_model import CoxPHSurvivalAnalysis
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-survival is required to run this analysis. "
            "Install dependencies with `pip install -r requirements/analysis.txt`."
        ) from exc

    if model_name == "cox":
        return CoxPHSurvivalAnalysis()
    return RandomSurvivalForest(
        n_estimators=300,
        min_samples_split=10,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1,
    )


def maybe_compute_survshap(model, x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: np.ndarray, output_dir: Path) -> None:
    try:
        from survshap import ModelSurvSHAP, SurvivalModelExplainer
    except Exception:
        return

    try:
        explainer = SurvivalModelExplainer(model=model, data=x_train, y=y_train)
        survshap = ModelSurvSHAP(random_state=42)
        survshap.fit(explainer=explainer, new_observations=x_test.iloc[: min(32, len(x_test))])
        result = survshap.result.copy()
        result.to_csv(output_dir / "survshap_summary.csv", index=False)

        if {"variable_name", "aggregated_change"}.issubset(result.columns):
            agg = (
                result.groupby("variable_name", as_index=False)["aggregated_change"]
                .mean()
                .sort_values("aggregated_change", ascending=False)
            )
            agg.to_csv(output_dir / "survshap_feature_ranking.csv", index=False)
    except Exception as exc:
        (output_dir / "survshap_error.txt").write_text(str(exc))


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)

    feature_columns = args.feature_columns or infer_feature_columns(train_df, args.dpi_column)
    x_train = train_df[feature_columns].copy()
    x_test = test_df[feature_columns].copy()
    y_train = to_survival_target(train_df)

    model = build_model(args.model)
    model.fit(x_train, y_train)

    test_risk = np.asarray(model.predict(x_test)).reshape(-1)
    try:
        from sksurv.metrics import concordance_index_censored
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-survival is required to compute concordance. "
            "Install dependencies with `pip install -r requirements/analysis.txt`."
        ) from exc
    c_index = concordance_index_censored(test_df["event"].astype(bool), test_df["time"].astype(float), test_risk)[0]

    summary = {
        "model": args.model,
        "dpi_column": args.dpi_column,
        "feature_columns": feature_columns,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "c_index": float(c_index),
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    pred_cols = ["time", "event"]
    if {"subject_id", "visit_id"}.issubset(test_df.columns):
        pred_cols = ["subject_id", "visit_id"] + pred_cols
    elif {"patient_id", "study_date"}.issubset(test_df.columns):
        pred_cols = ["patient_id", "study_date"] + pred_cols
    pred_df = test_df[pred_cols].copy()
    pred_df["risk_score"] = test_risk
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    if hasattr(model, "feature_importances_"):
        feat = pd.DataFrame({"feature": feature_columns, "importance": model.feature_importances_})
        feat.sort_values("importance", ascending=False).to_csv(output_dir / "feature_importance.csv", index=False)

    maybe_compute_survshap(model, x_train, x_test, y_train, output_dir)


if __name__ == "__main__":
    main()
