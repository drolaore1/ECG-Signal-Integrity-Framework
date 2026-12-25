# ECG Signal Integrity Framework

### A Cybersecurity-Oriented Framework for ECG Signal Integrity Monitoring Using Lightweight Machine Learning

A reproducible machine-learning framework for evaluating electrocardiogram (ECG) signal integrity across multiple databases.

The framework investigates the ability of lightweight anomaly-detection algorithms to distinguish clean ECG signals from controlled signal corruptions under within-database and cross-database evaluation conditions.

The study emphasizes detection reliability, false-positive behavior, patient-independent evaluation, statistical robustness, and computational efficiency.

> **Research scope:** This framework evaluates ECG signal integrity using simulated signal disturbances. It does not claim to detect or attribute confirmed real-world cyberattacks.

---

## 1. Overview

Electrocardiogram monitoring is an important component of connected healthcare and Internet of Medical Things (IoMT) systems.

ECG signals may be affected by noise, signal distortion, baseline drift, transmission problems, sensor faults, and potentially malicious signal manipulation.

Conventional ECG machine-learning research frequently focuses on cardiac classification and arrhythmia detection.

This framework instead investigates **ECG signal integrity monitoring**, emphasizing the reliability of anomaly detection under controlled corruption and cross-database distribution shift.

The research evaluates four lightweight machine-learning approaches using three publicly available ECG databases.

### Research objectives

1. Evaluate lightweight machine-learning models for ECG signal integrity monitoring.
2. Compare detection sensitivity and false-positive behavior.
3. Investigate generalization across independent ECG databases.
4. Assess performance under different corruption types and severity levels.
5. Evaluate patient-group independence and metric reproducibility.
6. Quantify statistical uncertainty and computational requirements.

---

## 2. ECG Databases

The framework uses three ECG databases distributed through PhysioNet.

| Database | Description | Role |
|---|---|---|
| MIT-BIH Arrhythmia Database | Ambulatory ECG recordings | Within-database evaluation and external-transfer source |
| PTB Diagnostic ECG Database | Diagnostic ECG recordings | Within-database evaluation and external-transfer target |
| INCART 12-lead Arrhythmia Database | Ambulatory multilead ECG recordings | Within-database evaluation and external-transfer target |

### Official dataset sources

**MIT-BIH Arrhythmia Database**

https://physionet.org/content/mitdb/

**PTB Diagnostic ECG Database**

https://physionet.org/content/ptbdb/

**INCART 12-lead Arrhythmia Database**

https://physionet.org/content/incartdb/

Raw ECG recordings are not redistributed in this repository.

Researchers should download the databases directly from PhysioNet and comply with their applicable data-use conditions.

---

## 3. Machine-Learning Models

Four anomaly-detection approaches are evaluated.

| Model | Description |
|---|---|
| One-Class Support Vector Machine (OCSVM) | Learns a decision boundary representing normal ECG feature distributions |
| Isolation Forest | Identifies anomalous observations through randomized feature-space partitioning |
| Local Outlier Factor (LOF) | Measures deviations from local neighborhood density |
| Autoencoder | Detects anomalies using reconstruction error |

The models are trained using clean ECG observations.

Corrupted ECG observations are used for evaluation rather than supervised attack-classification training.

---

## 4. Signal Processing

The framework applies a consistent signal-processing pipeline.

### Processing stages

1. ECG recording acquisition.
2. Selection of the configured ECG lead.
3. Signal filtering.
4. Resampling to 250 Hz.
5. Signal normalization.
6. Segmentation into nonoverlapping five-second windows.
7. Statistical feature extraction.
8. Anomaly scoring and threshold-based detection.

### Feature extraction

Ten statistical features are extracted from each ECG window.

These features characterize properties of the ECG signal distribution, variability, and amplitude behavior.

The exact feature definitions and processing parameters are implemented in:

`ecg_integrity_framework.py`

---

## 5. Simulated Signal Corruptions

Three categories of controlled ECG signal corruption are evaluated.

### 5.1 Additive noise

Artificial noise is introduced to evaluate robustness against signal contamination.

### 5.2 Signal distortion

Amplitude-related transformations are introduced to evaluate the detection of altered ECG signal characteristics.

### 5.3 Baseline drift

Low-frequency baseline disturbances are introduced to evaluate sensitivity to changes in signal stability.

Each corruption category is evaluated at three severity levels.

This produces nine corrupted evaluation conditions for each clean reference window.

**Important:** These corruptions represent controlled signal-integrity disturbances. They are not independently verified cybersecurity attacks.

---

## 6. Experimental Design

The framework includes five evaluation configurations.

### Within-database evaluation

Each database is independently partitioned into training, calibration, and testing groups.

The evaluations are:

1. MIT-BIH → MIT-BIH
2. PTB → PTB
3. INCART → INCART

### External-transfer evaluation

Models trained using MIT-BIH are evaluated on independent target databases.

4. MIT-BIH → PTB
5. MIT-BIH → INCART

For external transfer, the MIT-BIH-trained models and calibrated thresholds are retained without target-database retraining.

This design evaluates robustness under cross-database distribution shift.

---

## 7. Patient-Independent Evaluation

The framework implements source-supported patient-group separation to reduce identity leakage.

### MIT-BIH

Recording identifiers are used with the documented shared-subject exception for recordings 201 and 202.

These recordings are assigned to the same subject group.

### PTB

Patient-folder identifiers are used to group recordings belonging to the same patient.

### INCART

Patient identities are obtained from the database's official recording-to-patient mapping file:

`files-patients-diagnoses.txt`

### Verification

Training, calibration, and testing partitions are checked for:

- Patient-group overlap.
- Recording overlap.
- Inconsistent recording-to-patient assignments.

The corrected experiment reported:

```json
{
  "metric_verification_passed": true,
  "group_independence_passed": true,
  "patient_independence_verified": true,
  "evaluation_configurations": 5,
  "model_evaluation_rows": 20
}
```

These checks establish source-supported group-disjoint evaluation under the documented identity mappings.

They do not independently establish clinical validity or real-world deployment performance.

---

## 8. Evaluation Metrics

The following metrics are reported:

- Area Under the Receiver Operating Characteristic Curve (AUROC)
- Area Under the Precision-Recall Curve (AUPRC)
- Recall
- False-Positive Rate (FPR)
- Precision
- F1-score

Additional analyses include:

- Bootstrap confidence intervals.
- Pairwise statistical comparisons.
- Multiple-comparison correction.
- Corruption-severity analysis.
- Recording-level false-positive behavior.
- Computational benchmarking.

### Evaluation prevalence

The evaluation protocol generates nine corrupted observations for each clean reference observation.

Consequently, the evaluation contains approximately 90% corrupted examples.

This artificial prevalence affects precision, F1-score, and AUPRC.

These metrics should not be interpreted as estimates of expected performance under real-world corruption prevalence.

---

## 9. Experimental Results

The corrected experiment evaluated four models across five configurations.

### Selected within-database results

| Database | Model | AUROC | Recall | FPR |
|---|---|---:|---:|---:|
| MIT-BIH | OCSVM | 0.8424 | 0.5214 | 0.0033 |
| PTB | OCSVM | 0.8913 | 0.6752 | 0.0555 |
| INCART | OCSVM | 0.8554 | 0.4678 | 0.0118 |

### Selected external-transfer results

| Source | Target | Model | AUROC | Recall | FPR |
|---|---|---|---:|---:|---:|
| MIT-BIH | PTB | OCSVM | 0.8591 | 0.5623 | 0.0457 |
| MIT-BIH | INCART | OCSVM | 0.8230 | 0.6008 | 0.1104 |

These results illustrate the sensitivity–false-positive trade-off observed across evaluation settings.

They should not be interpreted as demonstrating that one model is universally superior.

Complete results for all four models are available in:

`results/combined_metrics.csv`

---

## 10. Computational Evaluation

The framework records computational measurements, including:

- Model training time.
- Serialized model size.
- Batch inference time.
- Single-window inference latency.
- Process memory measurements.

These measurements characterize the experimental software and hardware environment.

They do not establish full end-to-end latency or deployment readiness on resource-constrained IoMT devices.

---

## 11. Repository Structure

```text
ECG-Signal-Integrity-Framework/
│
├── README.md
├── ecg_integrity_framework.py
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── results/
│   ├── README.md
│   ├── combined_metrics.csv
│   ├── confidence_intervals.csv
│   ├── statistical_comparisons.csv
│   ├── corruption_severity.csv
│   ├── recording_fpr.csv
│   ├── computational_benchmark.csv
│   ├── metric_verification_report.csv
│   ├── dataset_independence_report.csv
│   ├── verification_summary.json
│   ├── patient_mapping_MIT_BIH.csv
│   ├── patient_mapping_PTB.csv
│   ├── patient_mapping_INCART.csv
│   └── protocol.json
│
├── figures/
│   ├── README.md
│   │
│   ├── png/
│   │   ├── README.md
│   │   └── *.png
│   │
│   └── pdf/
│       ├── README.md
│       └── *.pdf
│
└── docs/
    ├── DATASETS.md
    └── REPRODUCIBILITY.md
```

The exact contents of the results and figures directories depend on the files included in the release.

---

## 12. Installation

### Requirements

- Python 3.11 or newer, subject to dependency compatibility.
- NumPy
- Pandas
- SciPy
- scikit-learn
- WFDB
- Matplotlib
- Seaborn
- tqdm
- psutil
- statsmodels

Install dependencies using:

```bash
pip install -r requirements.txt
```

For exact reproduction, use the Python and package versions recorded in the experiment's `protocol.json`.

---

## 13. Running the Framework

Download the three ECG databases and retain their original directory structures.

Run:

```bash
python ecg_integrity_framework.py \
  --mit-dir "/path/to/mitdb" \
  --ptb-dir "/path/to/ptbdb" \
  --incart-dir "/path/to/incartdb" \
  --out "ECG_INTEGRITY_FINAL_RESULTS"
```

### Windows example

```cmd
python ecg_integrity_framework.py --mit-dir "C:\path\to\mitdb" --ptb-dir "C:\path\to\ptbdb" --incart-dir "C:\path\to\incartdb" --out "ECG_INTEGRITY_FINAL_RESULTS"
```

The framework generates performance metrics, statistical analyses, verification reports, and publication figures.

---

## 14. Reproducibility

The framework supports reproducibility through:

1. Documented preprocessing parameters.
2. Fixed random seeds.
3. Group-disjoint data partitioning.
4. Saved split manifests.
5. Source-supported patient-group assignments.
6. Frozen external-transfer models and thresholds.
7. Metric consistency verification.
8. Saved evaluation predictions.
9. Documented software and hardware information.

The experiment should be rerun using the same database versions, processing settings, and dependency versions for comparable results.

Minor numerical differences may arise from differences in software versions, numerical libraries, or hardware.

---

## 15. Limitations

The following limitations should be considered when interpreting the results.

**Simulated corruption:** The framework evaluates controlled signal disturbances rather than confirmed malicious attacks.

**Artificial evaluation prevalence:** The proportion of corrupted examples is substantially higher than might occur in operational environments.

**Cross-database differences:** ECG acquisition conditions, selected leads, sampling frequencies, and population characteristics vary across databases.

**Patient grouping:** Independence is established using the source-supported identity information available for each database.

**Computational evaluation:** Measurements are obtained in the reported experimental environment and do not represent validated embedded-device performance.

**Clinical applicability:** The framework is a research evaluation system and is not intended for clinical diagnosis or autonomous medical decision-making.

---

## 16. Intended Applications

The framework is intended for research involving:

- ECG signal integrity monitoring.
- Anomaly detection in physiological signals.
- Cybersecurity-oriented evaluation of connected healthcare systems.
- False-alarm reliability analysis.
- Cross-database robustness assessment.
- Lightweight machine-learning benchmarking.

It may provide a foundation for future investigations involving real-world signal manipulation, sensor compromise, and IoMT security monitoring.

---

## 17. Citation

If you use this framework, please cite the associated research publication once bibliographic information becomes available.

A formal citation will be added after publication.

---

## 18. License

The source code is distributed under the license included in the repository's `LICENSE` file.

The original ECG databases remain subject to their respective data-provider terms.

---

## 19. Disclaimer

This software is provided for academic research and reproducibility.

It is not a certified medical device, clinical diagnostic tool, or validated cybersecurity intrusion-detection product.

The authors make no claim that the simulated corruption experiments establish detection of actual malicious activity in deployed healthcare systems.
