# Reproducibility Guide

## ECG Signal Integrity Framework

This document describes how to reproduce the experimental
evaluation of lightweight machine-learning models for
ECG signal integrity monitoring.

## 1. Experimental Overview

The framework evaluates four models:

1. One-Class Support Vector Machine (OCSVM)
2. Isolation Forest
3. Local Outlier Factor (LOF)
4. Autoencoder

Three ECG databases are used:

- MIT-BIH Arrhythmia Database
- PTB Diagnostic ECG Database
- INCART 12-lead Arrhythmia Database

Five evaluation configurations are implemented:

1. MIT-BIH → MIT-BIH
2. PTB → PTB
3. INCART → INCART
4. MIT-BIH → PTB
5. MIT-BIH → INCART

The final evaluation contains 20 model-configuration
combinations.

---

## 2. Software Environment

The completed experimental execution used a Windows
environment with Python and standard scientific
computing libraries.

### Required Python Packages

- NumPy
- Pandas
- SciPy
- scikit-learn
- WFDB
- Matplotlib
- Seaborn
- tqdm
- psutil
- joblib

Install the dependencies using:

```bash
pip install -r requirements.txt
```

For exact reproduction, consult the software versions
recorded in `results/protocol.json`.

The dependency list in `requirements.txt` may permit
newer compatible versions, which are not guaranteed to
produce numerically identical results.

---

## 3. Obtain the ECG Databases

Download the datasets from PhysioNet.

### MIT-BIH

https://physionet.org/content/mitdb/

### PTB

https://physionet.org/content/ptbdb/

### INCART

https://physionet.org/content/incartdb/

Maintain the original database directory structures.

The INCART directory must contain:

`files-patients-diagnoses.txt`

This file is required for patient-independent evaluation.

---

## 4. Configure Dataset Locations

The framework accepts dataset paths through
command-line arguments.

Example directory structure:

```text
data/
├── mitdb/
├── ptbdb/
└── incartdb/
```

The directories may be stored outside the repository.

Raw ECG databases should not be committed to GitHub.

---

## 5. Run the Experiment

Execute:

```bash
python ecg_integrity_framework.py \
  --mit-dir "/path/to/mitdb" \
  --ptb-dir "/path/to/ptbdb" \
  --incart-dir "/path/to/incartdb" \
  --out "ECG_INTEGRITY_FINAL_RESULTS"
```

### Windows Example

```cmd
python ecg_integrity_framework.py --mit-dir "C:\path\to\mitdb" --ptb-dir "C:\path\to\ptbdb" --incart-dir "C:\path\to\incartdb" --out "ECG_INTEGRITY_FINAL_RESULTS"
```

The program loads the datasets, performs preprocessing,
trains the models, evaluates performance, and generates
verification reports.

---

## 6. Signal Processing

The experimental pipeline includes:

1. ECG recording loading.
2. Selection of the configured ECG lead.
3. Signal filtering.
4. Resampling to 250 Hz.
5. Signal normalization.
6. Segmentation into five-second windows.
7. Extraction of ten statistical features.
8. Anomaly scoring.

Exact preprocessing parameters are defined in
`ecg_integrity_framework.py` and documented in
`results/protocol.json`.

---

## 7. Simulated Signal Corruption

The framework evaluates three corruption categories:

- Additive noise
- Signal distortion
- Baseline drift

Each corruption category contains three severity levels.

This produces nine corrupted observations per clean
reference observation.

The resulting evaluation prevalence is approximately
90% corrupted observations.

These are controlled synthetic disturbances rather than
confirmed malicious cybersecurity attacks.

---

## 8. Model Training

Models are trained using clean ECG observations.

Calibration data are used to determine operating
thresholds according to the implemented protocol.

The test partition remains separate from training
and calibration.

### External Transfer

MIT-BIH-trained models are evaluated on PTB and INCART.

The source-trained models and calibrated thresholds
remain frozen during external evaluation.

No target-database retraining is performed in the
external-transfer configurations.

---

## 9. Patient Independence

Patient-group identifiers are derived from:

- MIT-BIH: source-supported subject grouping.
- PTB: original patient-folder identifiers.
- INCART: official recording-to-patient mapping.

The framework verifies that patient groups do not
overlap across training, calibration, and testing.

The final experiment reported:

```json
{
  "metric_verification_passed": true,
  "group_independence_passed": true,
  "patient_independence_verified": true,
  "evaluation_configurations": 5,
  "model_evaluation_rows": 20
}
```

These are automated verification results from the
corrected experimental execution.

---

## 10. Performance Evaluation

The framework reports:

- AUROC
- AUPRC
- Precision
- Recall
- False-positive rate
- F1-score

Additional analyses include:

- Bootstrap confidence intervals
- Statistical model comparisons
- Multiple-comparison correction
- Corruption-severity analysis
- Recording-level false-positive behavior

The numerical results are saved in the `results/`
directory.

---

## 11. Computational Evaluation

Computational measurements include:

- Model training time
- Serialized model size
- Batch inference time
- Single-window inference latency
- Process memory measurements

These results characterize the experimental computing
environment.

They do not establish full end-to-end latency on
embedded or deployed IoMT devices.

---

## 12. Generated Results

The framework generates experimental reports including:

```text
combined_metrics.csv
confidence_intervals.csv
statistical_comparisons.csv
corruption_severity.csv
recording_fpr.csv
computational_benchmark.csv
dataset_independence_report.csv
verification_summary.json
```

Patient-mapping reports include:

```text
patient_mapping_MIT_BIH.csv
patient_mapping_PTB.csv
patient_mapping_INCART.csv
```

The exact output structure may include additional
database-specific subdirectories and prediction files.

---

## 13. Figures

The framework generates publication figures in PNG
and PDF formats.

The repository organizes these under:

```text
figures/
├── png/
└── pdf/
```

The corresponding numerical results are available
in the `results/` directory.

---

## 14. Reproducibility Considerations

For the closest reproduction of the reported results:

1. Use the same database releases.
2. Use the same source code revision.
3. Use the same Python and dependency versions.
4. Preserve the configured random seed.
5. Preserve preprocessing parameters.
6. Preserve the patient-grouping rules.
7. Preserve model configurations.
8. Preserve calibration procedures.
9. Use the same evaluation protocol.
10. Compare regenerated outputs against the published results.

Differences in software versions, numerical libraries,
and hardware may affect timing measurements and some
numerical outputs.

---

## 15. Verification

The final experimental execution reported:

- Metric verification: Passed
- Group independence: Passed
- Patient identity verification: Passed

The corresponding evidence is provided through the
verification summary, patient-mapping reports, and
dataset-independence report.

---

## 16. Limitations

The framework evaluates simulated ECG signal corruption.

It does not establish the ability to detect or attribute
confirmed malicious attacks.

The artificial 90% corruption prevalence affects
precision, F1-score, and AUPRC.

Cross-database performance may be affected by differences
in acquisition equipment, leads, recording conditions,
and subject populations.

Computational benchmarks are specific to the experimental
environment and do not demonstrate deployment readiness.

The software is intended for research and is not a
clinical diagnostic system.
