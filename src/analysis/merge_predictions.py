import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_CENTERS = ("SITE_A", "SITE_B", "SITE_C", "SITE_D")
DEFAULT_PROJECT_SUBDIR = "project/study_release"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge DPI pickles with site-level clinical metadata.")
    parser.add_argument("--label-root", required=True, help="Root containing <SITE>/<PROJECT_SUBDIR>/info/label.csv")
    parser.add_argument("--prediction-root", required=True, help="Root containing image/<SITE>/predict_GBM_OS_mode_* pickles")
    parser.add_argument("--split-root", required=True, help="Directory containing <SITE>_train_list.json and <SITE>_test_list.json")
    parser.add_argument("--output-dir", required=True, help="Directory to write merged CSV tables")
    parser.add_argument("--project-subdir", default=DEFAULT_PROJECT_SUBDIR)
    parser.add_argument("--centers", nargs="+", default=list(DEFAULT_CENTERS))
    parser.add_argument("--include-cnn", action="store_true", help="Also merge CNN3D_scratch if available")
    return parser.parse_args()


def label_transform(row: pd.Series) -> dict:
    patient_id, study_date, who_grade, group, idh, mgmt, eor, age, gender, kps, duration, event = row
    return {
        "patient_id": str(int(patient_id)).zfill(8),
        "study_date": str(int(study_date)).zfill(8),
        "who_grade": int(who_grade) - 1,
        "group": int(group),
        "idh": int(idh),
        "mgmt": int(mgmt),
        "eor": int(eor),
        "kps": int(kps),
        "age": int(age),
        "gender": int(gender),
        "time": float(duration),
        "event": bool(event),
    }


def load_split_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    items = json.loads(path.read_text())
    return {str(int(x)).zfill(8) if not isinstance(x, str) else x.zfill(8) for x in items}


def load_prediction_map(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open("rb") as f:
        result_dict = pickle.load(f)
    output_map: dict[str, float] = {}
    for key, value in result_dict.items():
        output = value.get("output")
        output_map[key] = float(np.asarray(output).reshape(-1)[0]) if output is not None else np.nan
    return output_map


def prepare_center_table(label_root: Path, project_subdir: str, center: str) -> pd.DataFrame:
    label_path = label_root / center / project_subdir / "info" / "label.csv"
    df = pd.read_csv(label_path)
    drop_cols = ["op_date", "gbl", "1p19q", "duration", "progression_duration", "progression_duration_month", "progression_event"]
    df = df.drop(columns=drop_cols, errors="ignore")
    keep_cols = ["patient_id", "study_date", "who_grade", "group", "idh", "mgmt", "eor", "age", "gender", "kps", "duration_month", "event"]
    df = df[keep_cols]
    df = df.apply(label_transform, axis=1)
    return pd.DataFrame(df.tolist())


def main() -> None:
    args = parse_args()

    label_root = Path(args.label_root)
    prediction_root = Path(args.prediction_root)
    split_root = Path(args.split_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frames = []
    test_frames = []

    for center in args.centers:
        center_df = prepare_center_table(label_root, args.project_subdir, center)
        center_df["ViT3D_scratch"] = np.nan
        if args.include_cnn:
            center_df["CNN3D_scratch"] = np.nan

        vit_map = {
            **load_prediction_map(prediction_root / "image" / f"{center}_train" / "predict_GBM_OS_mode_ViT3D_scratch"),
            **load_prediction_map(prediction_root / "image" / center / "predict_GBM_OS_mode_ViT3D_scratch"),
        }
        for key, score in vit_map.items():
            patient_id, study_date = key.split("_")
            center_df.loc[
                (center_df["patient_id"] == patient_id) & (center_df["study_date"] == study_date),
                "ViT3D_scratch",
            ] = score

        if args.include_cnn:
            cnn_map = {
                **load_prediction_map(prediction_root / "image" / f"{center}_train" / "predict_GBM_OS_mode_CNN3D_scratch"),
                **load_prediction_map(prediction_root / "image" / center / "predict_GBM_OS_mode_CNN3D_scratch"),
            }
            for key, score in cnn_map.items():
                patient_id, study_date = key.split("_")
                center_df.loc[
                    (center_df["patient_id"] == patient_id) & (center_df["study_date"] == study_date),
                    "CNN3D_scratch",
                ] = score

        train_ids = load_split_ids(split_root / f"{center}_train_list.json")
        test_ids = load_split_ids(split_root / f"{center}_test_list.json")

        center_train = center_df[center_df["patient_id"].isin(train_ids)].copy()
        center_test = center_df[center_df["patient_id"].isin(test_ids)].copy()
        center_train["center"] = center
        center_test["center"] = center

        center_train.to_csv(output_dir / f"{center}_train.csv", index=False)
        center_test.to_csv(output_dir / f"{center}_test.csv", index=False)

        train_frames.append(center_train)
        test_frames.append(center_test)

    if train_frames:
        pd.concat(train_frames, axis=0).to_csv(output_dir / "train.csv", index=False)
    if test_frames:
        pd.concat(test_frames, axis=0).to_csv(output_dir / "test.csv", index=False)


if __name__ == "__main__":
    main()
