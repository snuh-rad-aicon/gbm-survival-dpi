# Prediction Pickle Schema

The DPI inference scripts write one pickle per site.

The pickle is a Python dictionary with the following shape:

```python
{
    "subject0001_visit0001": {
        "output": np.ndarray(shape=(1,)),
        "event": np.ndarray(...) or scalar,
        "duration": np.ndarray(...) or scalar,
    },
    ...
}
```

Key format:

- `<subject_id>_<visit_id>`
- both values are anonymized string identifiers in the merged clinical tables

Fields:

- `output`: DPI risk score for the study
- `event`: event indicator used by the inference code
- `duration`: observed survival time used by the inference code
