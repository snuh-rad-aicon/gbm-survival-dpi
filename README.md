# Deep Learning for Survival Prediction in Glioblastoma: Time-dependent Model Interpretability Using MRI, Clinical, and Molecular Data

**Lee J\*, Jeon YH\*, Jang J, Eum H, Kim M, Park SH, Park CK, Choi SH, Ahn SS, Choi KS.**
Radiol Artif Intell. Apr 29 2026. doi:[10.1148/ryai.250675](https://doi.org/10.1148/ryai.250675)

\* Junhyeok Lee and Young Hun Jeon contributed equally as co-first authors.

## Data

The image pipeline expects already-preprocessed multiparametric MRI laid out under `<DATA_ROOT>/<SITE>/<PROJECT_SUBDIR>/nifti/<SUBJECT_ID>/<VISIT_ID>/`, with the four sequences (T1, contrast-enhanced T1, T2, FLAIR) and a brain mask sitting alongside each visit. Defaults can be overridden through the `GBM_PROJECT_SUBDIR` and `GBM_METADATA_ROOT` environment variables.

Upstream preprocessing follows the paper's Methods: skull stripping, co-registration to T2WI, resampling to a uniform 1×1×4 mm grid, and a center-crop with zero-padding to a 192×224×48 voxel volume. Inside the scaffold, `med_transforms.py` then performs a final pad-or-crop to the network `input_size` declared in `configs/vit_cls.yaml` and applies per-sequence z-score normalization within the brain mask.

Clinical metadata can be supplied either as raw site-level `label.csv` files paired with the anonymized split JSONs under `data_spec/splits/`, or as pre-merged tabular CSVs that match the schema in `data_spec/clinical_table_template.csv`.

## Quick start

```bash
# A. DPI inference (swap ViT3D ↔ CNN3D for the SE-ResNeXt comparator)
pip install -r requirements/image_model.txt
bash scripts/run_dpi_inference.sh configs/vit_cls.yaml ViT3D image SITE_A
# → ./results/<input_mode>/<site>/predict_GBM_OS_mode_<MODEL>_scratch

# B. Merge clinical + DPI predictions
python src/analysis/merge_predictions.py \
  --label-root <metadata_root> --prediction-root <results> \
  --split-root data_spec/splits --output-dir <merged>

# C. Survival analysis + SurvSHAP(t)
pip install -r requirements/analysis.txt
bash scripts/run_survshap_analysis.sh <merged>/train.csv <merged>/SITE_C_test.csv <out>
```

If `survshap` is installed, step C exports a time-dependent SurvSHAP(t) summary via `survshap.ModelSurvSHAP`.

## How to cite

```bibtex
@article{doi:10.1148/ryai.250675,
  author  = {Lee, Junhyeok and Jeon, Young Hun and Jang, Joon and Eum, Heeseong and Kim, Minchul and Park, Sung Hye and Park, Chul-Kee and Choi, Seung Hong and Ahn, Sung Soo and Choi, Kyu Sung},
  title   = {Deep Learning for Survival Prediction in Glioblastoma: Time-dependent Model Interpretability Using MRI, Clinical, and Molecular Data},
  journal = {Radiology: Artificial Intelligence},
  volume  = {0},
  number  = {ja},
  pages   = {e250675},
  year    = {0},
  doi     = {10.1148/ryai.250675},
  note    = {PMID: 42053415},
  URL     = {https://doi.org/10.1148/ryai.250675},
  eprint  = {https://doi.org/10.1148/ryai.250675}
}
```
