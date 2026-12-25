"""
Beyond ECG Classification:
A Cybersecurity-Oriented Framework for ECG Signal Integrity Monitoring
Using Lightweight Machine Learning

Public research implementation.

This program evaluates controlled ECG signal corruption using:
    1. One-Class SVM
    2. Isolation Forest
    3. Local Outlier Factor
    4. Compact reconstruction Autoencoder

Databases:
    MIT-BIH
    PTB
    INCART

Evaluation:
    Three within-database configurations
    Two frozen external-transfer configurations

Scientific scope:
    Signal-integrity monitoring under controlled corruption.

This experiment does not establish malicious attack attribution,
clinical safety, or deployment readiness.
"""

import argparse
import hashlib
import json
import os
import platform
import time
import warnings

from fractions import Fraction
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
import wfdb

from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import skew, kurtosis, wilcoxon

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

TITLE = (
    "Beyond ECG Classification: A Cybersecurity-Oriented "
    "Framework for ECG Signal Integrity Monitoring "
    "Using Lightweight Machine Learning"
)

SEED = 42

TARGET_FS = 250
WINDOW_SECONDS = 5
MAX_WINDOWS_PER_RECORD = 100

TARGET_FPR = 0.05

BOOTSTRAP_ITERATIONS = 1500
BOOTSTRAP_BATCH = 100

INFERENCE_REPEATS = 30

METRIC_TOLERANCE = 1e-6

DATASETS = [
    "MIT_BIH",
    "PTB",
    "INCART",
]

MODELS = [
    "OCSVM",
    "IsolationForest",
    "LOF",
    "Autoencoder",
]

CORRUPTIONS = {
    "noise": [0.05, 0.10, 0.20],
    "distortion": [1.20, 1.50, 2.00],
    "drift": [0.20, 0.50, 1.00],
}

FEATURE_NAMES = [
    "mean",
    "standard_deviation",
    "range",
    "total_variation",
    "skewness",
    "kurtosis",
    "energy",
    "rms",
    "median",
    "iqr",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def make_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            default=str,
        )


def save_csv(rows, path, columns=None):
    df = pd.DataFrame(rows)

    if df.empty and columns is not None:
        df = pd.DataFrame(columns=columns)

    df.to_csv(path, index=False)

    return df


def stable_seed(*values):
    text = "|".join(map(str, values))

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:4],
        "big",
    )


def get_process_memory_mb():
    process = psutil.Process(os.getpid())

    return (
        process.memory_info().rss
        / (1024 ** 2)
    )


def get_cpu_information():
    information = {
        "processor": platform.processor(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_ram_gb": (
            psutil.virtual_memory().total
            / (1024 ** 3)
        ),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
    }

    return information


# ============================================================
# ECG PREPROCESSING
# ============================================================

def preprocess_signal(signal, fs):
    signal = np.asarray(
        signal,
        dtype=np.float64,
    )

    if len(signal) < 20:
        raise ValueError("Recording too short.")

    if not np.isfinite(signal).all():
        raise ValueError("Non-finite ECG samples.")

    high = min(
        40.0,
        0.95 * fs / 2,
    )

    if high <= 0.5:
        raise ValueError(
            "Invalid sampling frequency."
        )

    sos = butter(
        4,
        [0.5, high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    filtered = sosfiltfilt(
        sos,
        signal,
    )

    normalized = (
        filtered - filtered.mean()
    ) / (
        filtered.std() + 1e-9
    )

    return normalized


def resample_ecg(signal, original_fs):
    if np.isclose(
        original_fs,
        TARGET_FS,
    ):
        return np.asarray(signal)

    ratio = Fraction(
        TARGET_FS / original_fs
    ).limit_denominator(10000)

    return resample_poly(
        signal,
        ratio.numerator,
        ratio.denominator,
    )


def segment_signal(signal):
    length = (
        TARGET_FS * WINDOW_SECONDS
    )

    count = min(
        len(signal) // length,
        MAX_WINDOWS_PER_RECORD,
    )

    return [
        signal[
            i * length:
            (i + 1) * length
        ]
        for i in range(count)
    ]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(signal):
    x = np.asarray(
        signal,
        dtype=np.float64,
    )

    features = np.array([
        np.mean(x),
        np.std(x),
        np.ptp(x),
        np.sum(np.abs(np.diff(x))),
        skew(x),
        kurtosis(x),
        np.sum(x ** 2),
        np.sqrt(np.mean(x ** 2)),
        np.median(x),
        np.percentile(x, 75)
        - np.percentile(x, 25),
    ])

    if not np.isfinite(features).all():
        raise ValueError(
            "Non-finite extracted features."
        )

    return features


# ============================================================
# CONTROLLED SIGNAL CORRUPTION
# ============================================================

def corrupt_signal(signal, kind, severity, rng):
    x = np.asarray(
        signal,
        dtype=float,
    ).copy()

    if kind == "noise":
        x += rng.normal(
            0,
            severity,
            len(x),
        )

    elif kind == "distortion":
        start = len(x) // 3
        end = 2 * len(x) // 3

        x[start:end] *= severity

    elif kind == "drift":
        x += np.linspace(
            0,
            severity,
            len(x),
        )

    else:
        raise ValueError(
            f"Unknown corruption: {kind}"
        )

    return x


# ============================================================
# LEAD SELECTION
# ============================================================

def choose_channel(header, dataset):
    names = [
        str(name).strip().upper()
        for name in header.sig_name
    ]

    required = (
        "MLII"
        if dataset == "MIT_BIH"
        else "II"
    )

    if required not in names:
        return None, None

    index = names.index(required)

    return (
        index,
        header.sig_name[index],
    )


# ============================================================
# PATIENT IDENTIFICATION
# ============================================================

import re
from pathlib import Path


def load_incart_patient_mapping(incart_directory):
    """
    Load and validate INCART patient identities.

    Expected file structure:

        patient 1
        I01 I02
        Diagnosis information

        patient 2
        I03 I04 I05
        Diagnosis information

    The parser supports patient headings and recording
    identifiers appearing on separate lines.

    Validation:
        - 75 unique recordings
        - 32 unique patients
        - No duplicate recording assignments
        - No missing recording identifiers
    """

    import re
    from pathlib import Path

    mapping_file = (
        Path(incart_directory)
        / "files-patients-diagnoses.txt"
    )

    if not mapping_file.is_file():
        raise FileNotFoundError(
            f"INCART patient mapping not found: {mapping_file}"
        )

    mapping = {}
    current_patient = None

    lines = mapping_file.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line_number, line in enumerate(lines, start=1):

        line = line.strip()

        if not line:
            continue

        # Identify the current patient.
        patient_match = re.fullmatch(
            r"patient\s+(\d+)",
            line,
            flags=re.IGNORECASE,
        )

        if patient_match:

            current_patient = int(
                patient_match.group(1)
            )

            continue

        # Extract recording identifiers.
        recording_ids = re.findall(
            r"\bI\d{2}\b",
            line,
        )

        if not recording_ids:
            # Ignore diagnosis and descriptive lines.
            continue

        if current_patient is None:
            raise RuntimeError(
                "INCART recording found before patient "
                f"heading at line {line_number}: {line}"
            )

        for record_id in recording_ids:

            if record_id in mapping:
                raise RuntimeError(
                    "Duplicate INCART recording assignment: "
                    f"{record_id}"
                )

            mapping[record_id] = (
                f"INCART_PATIENT_{current_patient:02d}"
            )

    # --------------------------------------------------------
    # Validate recording coverage
    # --------------------------------------------------------

    expected_records = {
        f"I{i:02d}"
        for i in range(1, 76)
    }

    actual_records = set(mapping)

    missing = expected_records - actual_records
    unexpected = actual_records - expected_records

    if missing or unexpected:
        raise RuntimeError(
            "Invalid INCART patient mapping.\n"
            f"Missing: {sorted(missing)}\n"
            f"Unexpected: {sorted(unexpected)}"
        )

    # --------------------------------------------------------
    # Validate patient coverage
    # --------------------------------------------------------

    expected_patients = {
        f"INCART_PATIENT_{i:02d}"
        for i in range(1, 33)
    }

    actual_patients = set(mapping.values())

    missing_patients = (
        expected_patients - actual_patients
    )

    unexpected_patients = (
        actual_patients - expected_patients
    )

    if missing_patients or unexpected_patients:
        raise RuntimeError(
            "Invalid INCART patient identities.\n"
            f"Missing patients: {sorted(missing_patients)}\n"
            f"Unexpected patients: {sorted(unexpected_patients)}"
        )

    print(
        "\nINCART patient mapping verified:"
    )

    print(
        f"  Recordings: {len(mapping)}"
    )

    print(
        f"  Patients: {len(actual_patients)}"
    )

    return mapping


def get_group(
    header_path,
    dataset,
    incart_mapping=None,
):
    """
    Return a source-supported patient grouping identifier.

    MIT-BIH:
        Recordings 201 and 202 share one subject.

    PTB:
        Patient-folder identifiers are used.

    INCART:
        Official recording-to-patient mapping is used.
    """

    record_id = Path(header_path).stem

    if dataset == "PTB":

        patient_folder = Path(header_path).parent.name

        if not re.fullmatch(
            r"patient\d+",
            patient_folder,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                f"Invalid PTB patient folder: {patient_folder}"
            )

        return patient_folder

    if dataset == "MIT_BIH":

        if record_id in {"201", "202"}:
            return "MIT_PATIENT_201_202"

        return f"MIT_RECORD_{record_id}"

    if dataset == "INCART":

        if incart_mapping is None:
            raise RuntimeError(
                "INCART patient mapping has not been loaded."
            )

        if record_id not in incart_mapping:
            raise ValueError(
                f"Unknown INCART recording: {record_id}"
            )

        return incart_mapping[record_id]

    raise ValueError(
        f"Unknown dataset: {dataset}"
    )


def get_grouping_status(dataset):
    units = {"PTB": "patient_folder", "INCART": "official_patient_id", "MIT_BIH": "source_supported_subject_group"}
    if dataset not in units:
        raise ValueError(dataset)
    return {"grouping_unit": units[dataset], "verification_note": "Source-derived identity and split overlap audited"}


# ============================================================
# DATABASE LOADING
# ============================================================

def load_database(path, dataset):
    path = Path(path)

    incart_mapping = None

    if dataset == "INCART":
        incart_mapping = load_incart_patient_mapping(
            path
        )

    headers = sorted(
        path.rglob("*.hea")
    )

    if not headers:
        raise RuntimeError(
            f"No WFDB headers found: {path}"
        )

    rows = []
    inventory = []
    excluded = []

    for header_path in tqdm(
        headers,
        desc=f"Loading {dataset}",
        unit="record",
    ):
        record_path = (
            header_path.with_suffix("")
        )

        group = get_group(header_path, dataset, incart_mapping)
        try:
            header = wfdb.rdheader(
                str(record_path)
            )

            channel, lead = choose_channel(
                header,
                dataset,
            )

            if channel is None:
                excluded.append({
                    "dataset": dataset,
                    "recording": str(record_path),
                    "reason": (
                        "Required lead unavailable"
                    ),
                })
                continue

            fs = float(header.fs)

            max_samples = min(
                header.sig_len,
                int(
                    WINDOW_SECONDS
                    * MAX_WINDOWS_PER_RECORD
                    * fs
                ),
            )

            record = wfdb.rdrecord(
                str(record_path),
                sampfrom=0,
                sampto=max_samples,
                channels=[channel],
            )

            processed = preprocess_signal(
                record.p_signal[:, 0],
                fs,
            )

            standardized = resample_ecg(
                processed,
                fs,
            )

            windows = segment_signal(
                standardized
            )

            if not windows:
                raise ValueError(
                    "No complete ECG windows."
                )

            inventory.append({
                "dataset": dataset,
                "recording": str(record_path),
                "group": group,
                "lead": lead,
                "original_fs": fs,
                "target_fs": TARGET_FS,
                "windows": len(windows),
            })

            for index, window in enumerate(windows):
                rows.append({
                    "dataset": dataset,
                    "recording": str(record_path),
                    "group": group,
                    "window": index,
                    "lead": lead,
                    "signal": window,
                    "features": extract_features(window),
                })

        except Exception as error:
            excluded.append({
                "dataset": dataset,
                "recording": str(record_path),
                "reason": str(error),
            })

    if not rows:
        raise RuntimeError(
            f"No usable windows: {dataset}"
        )

    return (
        rows,
        pd.DataFrame(inventory),
        pd.DataFrame(excluded),
    )


# ============================================================
# GROUP-DISJOINT SPLITTING
# ============================================================

def split_database(rows):
    groups = np.asarray([
        row["group"]
        for row in rows
    ])

    indices = np.arange(len(rows))

    if len(set(groups)) < 5:
        raise RuntimeError(
            "Insufficient independent groups."
        )

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=0.40,
        random_state=SEED,
    )

    train_idx, remainder = next(
        first.split(
            indices,
            groups=groups,
        )
    )

    second = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEED + 1,
    )

    cal_local, test_local = next(
        second.split(
            remainder,
            groups=groups[remainder],
        )
    )

    cal_idx = remainder[cal_local]
    test_idx = remainder[test_local]

    train = [
        rows[i] for i in train_idx
    ]

    calibration = [
        rows[i] for i in cal_idx
    ]

    test = [
        rows[i] for i in test_idx
    ]

    return train, calibration, test


# ============================================================
# DATASET INDEPENDENCE AUDIT
# ============================================================

def verify_dataset_independence(dataset, train, calibration, test):
    partitions = {"train": train, "calibration": calibration, "test": test}
    groups = {k: {r["group"] for r in v} for k, v in partitions.items()}
    recordings = {k: {r["recording"] for r in v} for k, v in partitions.items()}
    if any(not v for v in partitions.values()):
        raise RuntimeError(f"Empty partition: {dataset}")
    identity = {}
    for rows in partitions.values():
        for row in rows:
            rec, group = str(row["recording"]), str(row["group"])
            if not rec or not group or (rec in identity and identity[rec] != group):
                raise RuntimeError(f"Inconsistent patient identity: {rec}")
            identity[rec] = group
    incart_map = load_incart_patient_mapping(Path(next(iter(identity))).parent) if dataset == "INCART" else None
    for rec, group in identity.items():
        expected = get_group(Path(rec).with_suffix(".hea"), dataset, incart_map)
        if group != expected:
            raise RuntimeError(f"Source patient identity mismatch: {rec}")
    pairs = [("train", "calibration"), ("train", "test"), ("calibration", "test")]
    group_counts = [len(groups[a] & groups[b]) for a, b in pairs]
    record_counts = [len(recordings[a] & recordings[b]) for a, b in pairs]
    if any(group_counts) or any(record_counts):
        raise RuntimeError(f"Patient or recording leakage: {dataset}: {group_counts}, {record_counts}")
    return {
        "Database": dataset, "GroupingUnit": get_grouping_status(dataset)["grouping_unit"],
        "TrainingGroups": len(groups["train"]), "CalibrationGroups": len(groups["calibration"]),
        "TestingGroups": len(groups["test"]), "TrainingWindows": len(train),
        "CalibrationWindows": len(calibration), "TestingWindows": len(test),
        "TrainCalibrationOverlap": group_counts[0], "TrainTestOverlap": group_counts[1],
        "CalibrationTestOverlap": group_counts[2], "TotalOverlap": sum(group_counts),
        "RecordingOverlap": sum(record_counts), "GroupDisjoint": not any(group_counts),
        "PatientIndependenceVerified": not any(group_counts) and not any(record_counts),
        "VerificationNote": "Source-derived identities matched; no cross-partition patient/recording overlap",
    }


def save_patient_mapping_report(rows, dataset, root):
    identities = {}
    for row in rows:
        rec, group = str(row["recording"]), str(row["group"])
        if rec in identities and identities[rec] != group:
            raise RuntimeError(f"Inconsistent patient identity: {rec}")
        identities[rec] = group
    pd.DataFrame([{"Database": dataset, "Recording": rec, "PatientGroup": group}
                  for rec, group in sorted(identities.items())]).to_csv(
                      Path(root) / f"patient_mapping_{dataset}.csv", index=False)


def save_split_manifest(
    dataset,
    train,
    calibration,
    test,
    output,
):
    rows = []

    for split_name, subset in [
        ("train", train),
        ("calibration", calibration),
        ("test", test),
    ]:
        for row in subset:
            rows.append({
                "dataset": dataset,
                "split": split_name,
                "recording": row["recording"],
                "group": row["group"],
                "window": row["window"],
                "lead": row["lead"],
            })

    return save_csv(
        rows,
        output / "split_manifest.csv",
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models():
    return {
        "OCSVM": OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05,
        ),

        "IsolationForest": IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=SEED,
            n_jobs=1,
        ),

        "LOF": LocalOutlierFactor(
            n_neighbors=20,
            novelty=True,
        ),

        "Autoencoder": MLPRegressor(
            hidden_layer_sizes=(32, 16, 32),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            max_iter=300,
            random_state=SEED,
        ),
    }


def anomaly_scores(name, model, X):
    if name == "Autoencoder":
        reconstructed = model.predict(X)

        return np.mean(
            (X - reconstructed) ** 2,
            axis=1,
        )

    return -model.score_samples(X)


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_threshold(scores):
    scores = np.sort(
        np.asarray(
            scores,
            dtype=float,
        )
    )

    n = len(scores)

    if n < 20:
        raise RuntimeError(
            "Insufficient calibration observations."
        )

    rank = int(
        np.ceil(
            (n + 1)
            * (1 - TARGET_FPR)
        )
    )

    rank = min(
        max(rank, 1),
        n,
    )

    return float(
        scores[rank - 1]
    )


# ============================================================
# COMPUTATIONAL BENCHMARKING
# ============================================================

def benchmark_training(
    name,
    model,
    X,
):
    memory_before = get_process_memory_mb()

    start = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        if name == "Autoencoder":
            model.fit(X, X)
        else:
            model.fit(X)

    elapsed = (
        time.perf_counter() - start
    )

    memory_after = get_process_memory_mb()

    return model, {
        "TrainingSeconds": elapsed,
        "ProcessRSSBeforeTrainingMB":
            memory_before,
        "ProcessRSSAfterTrainingMB":
            memory_after,
        "TrainingWarnings": " | ".join(
            str(w.message)
            for w in caught
        ),
    }


def benchmark_inference(
    name,
    model,
    X,
):
    if len(X) == 0:
        raise ValueError(
            "Empty inference benchmark."
        )

    # Warm-up
    anomaly_scores(
        name,
        model,
        X,
    )

    batch_times = []
    rss_samples = []

    for _ in range(INFERENCE_REPEATS):
        rss_samples.append(
            get_process_memory_mb()
        )

        start = time.perf_counter()

        anomaly_scores(
            name,
            model,
            X,
        )

        elapsed = (
            time.perf_counter() - start
        )

        batch_times.append(elapsed)

        rss_samples.append(
            get_process_memory_mb()
        )

    # Single-window inference
    single_times = []

    single_X = X[:1]

    anomaly_scores(
        name,
        model,
        single_X,
    )

    for _ in range(INFERENCE_REPEATS):
        start = time.perf_counter()

        anomaly_scores(
            name,
            model,
            single_X,
        )

        single_times.append(
            time.perf_counter() - start
        )

    return {
        "MedianBatchSeconds":
            float(np.median(batch_times)),
        "P95BatchSeconds":
            float(np.percentile(batch_times, 95)),
        "MedianBatchMillisecondsPerWindow":
            float(
                1000
                * np.median(batch_times)
                / len(X)
            ),
        "MedianSingleWindowMilliseconds":
            float(
                1000
                * np.median(single_times)
            ),
        "MeasuredRSSMaximumMB":
            float(max(rss_samples)),
        "BenchmarkWindows": len(X),
        "InferenceRepeats":
            INFERENCE_REPEATS,
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_database(
    dataset,
    rows,
    output,
):
    train, calibration, test = (
        split_database(rows)
    )

    independence = (
        verify_dataset_independence(
            dataset,
            train,
            calibration,
            test,
        )
    )

    save_split_manifest(
        dataset,
        train,
        calibration,
        test,
        output,
    )

    X_train = np.asarray([
        row["features"]
        for row in train
    ])

    X_cal = np.asarray([
        row["features"]
        for row in calibration
    ])

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    )

    X_cal = scaler.transform(
        X_cal
    )

    if len(X_train) <= 20:
        raise RuntimeError(
            "Insufficient training windows."
        )

    joblib.dump(
        scaler,
        output / "feature_scaler.joblib",
    )

    trained = {}
    training_rows = []

    for name, model in create_models().items():
        print(
            f"Training {dataset}: {name}"
        )

        model, benchmark = benchmark_training(
            name,
            model,
            X_train,
        )

        calibration_scores = anomaly_scores(
            name,
            model,
            X_cal,
        )

        threshold = calibrate_threshold(
            calibration_scores
        )

        model_path = (
            output / f"{name}.joblib"
        )

        joblib.dump(
            model,
            model_path,
        )

        model_size_mb = (
            model_path.stat().st_size
            / (1024 ** 2)
        )

        trained[name] = {
            "model": model,
            "threshold": threshold,
            "model_size_mb": model_size_mb,
            **benchmark,
        }

        training_rows.append({
            "Database": dataset,
            "Model": name,
            "Threshold": threshold,
            "CalibrationFPR":
                float(
                    np.mean(
                        calibration_scores > threshold
                    )
                ),
            "ModelSizeMB": model_size_mb,
            **benchmark,
        })

    save_csv(
        training_rows,
        output / "training_summary.csv",
    )

    return (
        scaler,
        trained,
        test,
        independence,
    )


# ============================================================
# TEST OBSERVATION GENERATION
# ============================================================

def prepare_test_data(rows):
    X = []
    labels = []
    metadata = []

    scenarios = [
        ("clean", 0.0)
    ]

    for kind, levels in CORRUPTIONS.items():
        for severity in levels:
            scenarios.append(
                (kind, severity)
            )

    for row in tqdm(
        rows,
        desc="Preparing evaluation observations",
        leave=False,
    ):
        for kind, severity in scenarios:
            if kind == "clean":
                signal = row["signal"]
                label = 0

            else:
                rng = np.random.default_rng(
                    stable_seed(
                        SEED,
                        row["recording"],
                        row["window"],
                        kind,
                        severity,
                    )
                )

                signal = corrupt_signal(
                    row["signal"],
                    kind,
                    severity,
                    rng,
                )

                label = 1

            X.append(
                extract_features(signal)
            )

            labels.append(label)

            metadata.append({
                "dataset": row["dataset"],
                "recording": row["recording"],
                "group": row["group"],
                "window": row["window"],
                "lead": row["lead"],
                "corruption": kind,
                "severity": severity,
            })

    return (
        np.asarray(X),
        np.asarray(labels, dtype=int),
        pd.DataFrame(metadata),
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y,
    scores,
    threshold,
):
    prediction = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "AUROC": float(
            roc_auc_score(y, scores)
        ),
        "AUPRC": float(
            average_precision_score(y, scores)
        ),
        "Precision": float(
            precision_score(
                y,
                prediction,
                zero_division=0,
            )
        ),
        "Recall": float(
            recall_score(
                y,
                prediction,
                zero_division=0,
            )
        ),
        "F1": float(
            f1_score(
                y,
                prediction,
                zero_division=0,
            )
        ),
        "FPR": float(
            fp / max(1, fp + tn)
        ),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_models(
    scaler,
    trained,
    test_rows,
    experiment,
    source,
    target,
    output,
):
    X, y, metadata = prepare_test_data(
        test_rows
    )

    X = scaler.transform(X)

    metric_rows = []
    prediction_rows = []
    computational_rows = []

    for name, item in trained.items():
        model = item["model"]
        threshold = item["threshold"]

        scores = anomaly_scores(
            name,
            model,
            X,
        )

        prediction = (
            scores > threshold
        ).astype(int)

        metrics = calculate_metrics(
            y,
            scores,
            threshold,
        )

        benchmark = benchmark_inference(
            name,
            model,
            X,
        )

        metric_rows.append({
            "Experiment": experiment,
            "Source": source,
            "Target": target,
            "Model": name,
            "Threshold": threshold,
            **metrics,
        })

        computational_rows.append({
            "Experiment": experiment,
            "Source": source,
            "Target": target,
            "Model": name,
            "TrainingSeconds":
                item["TrainingSeconds"],
            "ModelSizeMB":
                item["model_size_mb"],
            **benchmark,
        })

        for i in range(len(y)):
            prediction_rows.append({
                **metadata.iloc[i].to_dict(),
                "experiment": experiment,
                "source": source,
                "target": target,
                "model": name,
                "label": int(y[i]),
                "score": float(scores[i]),
                "threshold": float(threshold),
                "prediction": int(prediction[i]),
            })

    metrics_df = save_csv(
        metric_rows,
        output / "metrics.csv",
    )

    predictions_df = save_csv(
        prediction_rows,
        output / "predictions.csv",
    )

    computational_df = save_csv(
        computational_rows,
        output / "computational_benchmark.csv",
    )

    return (
        metrics_df,
        predictions_df,
        computational_df,
    )


# ============================================================
# METRIC REPRODUCIBILITY AUDIT
# ============================================================

def verify_metrics(
    reported_metrics,
    predictions,
):
    verification = []

    keys = [
        "experiment",
        "source",
        "target",
        "model",
    ]

    for group_keys, subset in predictions.groupby(
        keys
    ):
        experiment, source, target, model = (
            group_keys
        )

        reported = reported_metrics[
            (
                reported_metrics["Experiment"]
                == experiment
            )
            & (
                reported_metrics["Source"]
                == source
            )
            & (
                reported_metrics["Target"]
                == target
            )
            & (
                reported_metrics["Model"]
                == model
            )
        ]

        if len(reported) != 1:
            raise RuntimeError(
                "Missing or duplicated reported metrics."
            )

        reported = reported.iloc[0]

        y = subset["label"].to_numpy()
        scores = subset["score"].to_numpy()
        threshold = float(
            reported["Threshold"]
        )

        recalculated = calculate_metrics(
            y,
            scores,
            threshold,
        )

        stored_prediction = (
            subset["prediction"].to_numpy()
        )

        expected_prediction = (
            scores > threshold
        ).astype(int)

        prediction_match = bool(
            np.array_equal(
                stored_prediction,
                expected_prediction,
            )
        )

        for metric in [
            "AUROC",
            "AUPRC",
            "Precision",
            "Recall",
            "F1",
            "FPR",
            "TP",
            "TN",
            "FP",
            "FN",
        ]:
            reported_value = float(
                reported[metric]
            )

            recalculated_value = float(
                recalculated[metric]
            )

            difference = abs(
                reported_value
                - recalculated_value
            )

            passed = (
                difference <= METRIC_TOLERANCE
                and prediction_match
            )

            verification.append({
                "Experiment": experiment,
                "Source": source,
                "Target": target,
                "Model": model,
                "Metric": metric,
                "Reported": reported_value,
                "Recalculated": recalculated_value,
                "AbsoluteDifference": difference,
                "PredictionThresholdMatch":
                    prediction_match,
                "Passed": passed,
            })

    report = pd.DataFrame(
        verification
    )

    if not report["Passed"].all():
        raise RuntimeError(
            "Metric verification failed."
        )

    return report


# ============================================================
# GROUP BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def bootstrap_ci(
    dataframe,
    metric,
    seed,
):
    y = dataframe[
        "label"
    ].to_numpy(dtype=int)

    scores = dataframe[
        "score"
    ].to_numpy(dtype=float)

    prediction = dataframe[
        "prediction"
    ].to_numpy(dtype=int)

    codes, groups = pd.factorize(
        dataframe["group"],
        sort=True,
    )

    n_groups = len(groups)

    if n_groups < 2:
        return np.nan, np.nan

    indices = [
        np.flatnonzero(codes == g)
        for g in range(n_groups)
    ]

    rng = np.random.default_rng(seed)

    estimates = np.full(
        BOOTSTRAP_ITERATIONS,
        np.nan,
    )

    tp = np.zeros(n_groups)
    fp = np.zeros(n_groups)
    tn = np.zeros(n_groups)
    fn = np.zeros(n_groups)

    for g, idx in enumerate(indices):
        yg = y[idx]
        pg = prediction[idx]

        tp[g] = np.sum(
            (yg == 1) & (pg == 1)
        )

        fp[g] = np.sum(
            (yg == 0) & (pg == 1)
        )

        tn[g] = np.sum(
            (yg == 0) & (pg == 0)
        )

        fn[g] = np.sum(
            (yg == 1) & (pg == 0)
        )

    with tqdm(
        total=BOOTSTRAP_ITERATIONS,
        desc=f"Bootstrap {metric}",
        leave=False,
    ) as progress:

        completed = 0

        while completed < BOOTSTRAP_ITERATIONS:
            batch = min(
                BOOTSTRAP_BATCH,
                BOOTSTRAP_ITERATIONS - completed,
            )

            draws = rng.integers(
                0,
                n_groups,
                size=(batch, n_groups),
            )

            if metric in ("Recall", "FPR"):
                if metric == "Recall":
                    numerator = (
                        tp[draws].sum(axis=1)
                    )

                    denominator = (
                        tp[draws] + fn[draws]
                    ).sum(axis=1)

                else:
                    numerator = (
                        fp[draws].sum(axis=1)
                    )

                    denominator = (
                        fp[draws] + tn[draws]
                    ).sum(axis=1)

                values = np.divide(
                    numerator,
                    denominator,
                    out=np.full(
                        batch,
                        np.nan,
                    ),
                    where=denominator > 0,
                )

                estimates[
                    completed:completed + batch
                ] = values

            else:
                for j, sampled_groups in enumerate(draws):
                    sampled_indices = np.concatenate(
                        [
                            indices[g]
                            for g in sampled_groups
                        ]
                    )

                    sampled_y = y[
                        sampled_indices
                    ]

                    sampled_scores = scores[
                        sampled_indices
                    ]

                    if len(np.unique(sampled_y)) < 2:
                        continue

                    if metric == "AUROC":
                        value = roc_auc_score(
                            sampled_y,
                            sampled_scores,
                        )

                    elif metric == "AUPRC":
                        value = average_precision_score(
                            sampled_y,
                            sampled_scores,
                        )

                    else:
                        raise ValueError(metric)

                    estimates[
                        completed + j
                    ] = value

            completed += batch
            progress.update(batch)

    valid = estimates[
        np.isfinite(estimates)
    ]

    if len(valid) == 0:
        return np.nan, np.nan

    return (
        float(np.quantile(valid, 0.025)),
        float(np.quantile(valid, 0.975)),
    )


def calculate_confidence_intervals(
    predictions,
):
    results = []

    grouped = list(
        predictions.groupby(
            [
                "experiment",
                "source",
                "target",
                "model",
            ]
        )
    )

    metrics = [
        "AUROC",
        "AUPRC",
        "Recall",
        "FPR",
    ]

    for keys, subset in tqdm(
        grouped,
        desc="Confidence intervals",
    ):
        experiment, source, target, model = (
            keys
        )

        for metric in metrics:
            lower, upper = bootstrap_ci(
                subset,
                metric,
                stable_seed(
                    SEED,
                    experiment,
                    source,
                    target,
                    model,
                    metric,
                ),
            )

            results.append({
                "Experiment": experiment,
                "Source": source,
                "Target": target,
                "Model": model,
                "Metric": metric,
                "CI_Lower": lower,
                "CI_Upper": upper,
                "ConfidenceLevel": 0.95,
            })

    return pd.DataFrame(results)


# ============================================================
# CORRUPTION SEVERITY ANALYSIS
# ============================================================

def severity_analysis(predictions):
    corrupted = predictions[
        predictions["label"] == 1
    ]

    columns = [
        "experiment",
        "source",
        "target",
        "model",
        "corruption",
        "severity",
    ]

    results = []

    for keys, subset in corrupted.groupby(columns):
        (
            experiment,
            source,
            target,
            model,
            corruption,
            severity,
        ) = keys

        results.append({
            "Experiment": experiment,
            "Source": source,
            "Target": target,
            "Model": model,
            "Corruption": corruption,
            "Severity": severity,
            "Recall": float(
                subset["prediction"].mean()
            ),
            "N": len(subset),
        })

    return pd.DataFrame(results)


# ============================================================
# RECORDING-LEVEL FALSE-POSITIVE RATE
# ============================================================

def recording_fpr_analysis(predictions):
    clean = predictions[
        predictions["label"] == 0
    ]

    return clean.groupby(
        [
            "experiment",
            "source",
            "target",
            "model",
            "group",
        ],
        as_index=False,
    ).agg(
        FPR=("prediction", "mean"),
        N=("prediction", "size"),
    )


# ============================================================
# PAIRED STATISTICAL COMPARISONS
# ============================================================

def paired_model_comparisons(recording_fpr):
    results = []

    for keys, subset in recording_fpr.groupby(
        ["experiment", "source", "target"]
    ):
        experiment, source, target = keys

        pivot = subset.pivot_table(
            index="group",
            columns="model",
            values="FPR",
        )

        family = []

        for model_a, model_b in combinations(
            MODELS,
            2,
        ):
            if (
                model_a not in pivot.columns
                or model_b not in pivot.columns
            ):
                continue

            paired = pivot[
                [model_a, model_b]
            ].dropna()

            if len(paired) < 2:
                continue

            differences = (
                paired[model_a]
                - paired[model_b]
            ).to_numpy()

            if np.allclose(differences, 0):
                p_value = 1.0

            else:
                try:
                    p_value = float(
                        wilcoxon(
                            differences,
                            alternative="two-sided",
                            zero_method="wilcox",
                        ).pvalue
                    )

                except ValueError:
                    p_value = np.nan

            family.append({
                "Experiment": experiment,
                "Source": source,
                "Target": target,
                "ModelA": model_a,
                "ModelB": model_b,
                "Groups": len(paired),
                "MeanFPRDifference":
                    float(np.mean(differences)),
                "MedianFPRDifference":
                    float(np.median(differences)),
                "PValue": p_value,
            })

        if not family:
            continue

        family_df = pd.DataFrame(family)

        family_df["HolmAdjustedP"] = np.nan
        family_df["RejectAt005"] = False

        valid = family_df["PValue"].notna()

        if valid.any():
            rejected, adjusted, _, _ = multipletests(
                family_df.loc[valid, "PValue"],
                alpha=0.05,
                method="holm",
            )

            family_df.loc[
                valid,
                "HolmAdjustedP",
            ] = adjusted

            family_df.loc[
                valid,
                "RejectAt005",
            ] = rejected

        results.append(family_df)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True,
    )


# ============================================================
# FIGURE GENERATION
# ============================================================

def save_figure(fig, output, name):
    fig.tight_layout()

    fig.savefig(
        output / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def generate_figures(
    metrics,
    predictions,
    severity,
    output,
):
    output = make_dir(output)

    # ROC and precision-recall curves
    for keys, subset in predictions.groupby(
        ["experiment", "source", "target"]
    ):
        experiment, source, target = keys

        fig_roc, ax_roc = plt.subplots(
            figsize=(7, 6)
        )

        fig_pr, ax_pr = plt.subplots(
            figsize=(7, 6)
        )

        for model in MODELS:
            data = subset[
                subset["model"] == model
            ]

            if data.empty:
                continue

            y = data["label"].to_numpy()
            scores = data["score"].to_numpy()

            fpr, tpr, _ = roc_curve(
                y,
                scores,
            )

            auc = roc_auc_score(
                y,
                scores,
            )

            ax_roc.plot(
                fpr,
                tpr,
                linewidth=2,
                label=f"{model}: {auc:.3f}",
            )

            precision, recall, _ = (
                precision_recall_curve(
                    y,
                    scores,
                )
            )

            ap = average_precision_score(
                y,
                scores,
            )

            ax_pr.plot(
                recall,
                precision,
                linewidth=2,
                label=f"{model}: {ap:.3f}",
            )

        ax_roc.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
        )

        ax_roc.set_xlabel(
            "False-positive rate"
        )

        ax_roc.set_ylabel(
            "True-positive rate"
        )

        ax_roc.set_title(
            f"ROC: {source} to {target}"
        )

        ax_roc.legend()

        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")

        ax_pr.set_title(
            f"Precision-Recall: {source} to {target}"
        )

        ax_pr.legend()

        save_figure(
            fig_roc,
            output,
            f"ROC_{experiment}_{source}_{target}",
        )

        save_figure(
            fig_pr,
            output,
            f"PR_{experiment}_{source}_{target}",
        )

    # False-alarm reliability
    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    labels = [
        f"{row.Source}->{row.Target}\n{row.Model}"
        for row in metrics.itertuples()
    ]

    ax.bar(
        np.arange(len(metrics)),
        metrics["FPR"],
    )

    ax.axhline(
        TARGET_FPR,
        color="red",
        linestyle="--",
        label="Nominal calibration target",
    )

    ax.set_xticks(
        np.arange(len(labels))
    )

    ax.set_xticklabels(
        labels,
        rotation=75,
        ha="right",
    )

    ax.set_ylabel(
        "Observed test false-positive rate"
    )

    ax.set_ylim(0, 1.05)
    ax.set_title(
        "False-Alarm Reliability"
    )
    ax.legend()

    save_figure(
        fig,
        output,
        "False_Alarm_Reliability",
    )

    # External transfer
    external = metrics[
        metrics["Experiment"]
        == "external_transfer"
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharey=True,
    )

    for ax, target in zip(
        axes,
        ["PTB", "INCART"],
    ):
        data = external[
            external["Target"] == target
        ]

        recalls = []
        fprs = []

        for model in MODELS:
            row = data[
                data["Model"] == model
            ]

            recalls.append(
                float(row.iloc[0]["Recall"])
            )

            fprs.append(
                float(row.iloc[0]["FPR"])
            )

        x = np.arange(len(MODELS))
        width = 0.35

        ax.bar(
            x - width / 2,
            recalls,
            width,
            label="Recall",
        )

        ax.bar(
            x + width / 2,
            fprs,
            width,
            label="FPR",
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            MODELS,
            rotation=35,
            ha="right",
        )

        ax.set_title(
            f"MIT-BIH to {target}"
        )

        ax.set_ylim(0, 1.05)

    axes[0].legend()

    save_figure(
        fig,
        output,
        "External_Transfer",
    )

    # Corruption severity
    within = severity[
        severity["Experiment"]
        == "within_database"
    ]

    for dataset in DATASETS:
        for corruption in CORRUPTIONS:
            subset = within[
                (within["Target"] == dataset)
                & (
                    within["Corruption"]
                    == corruption
                )
            ]

            if subset.empty:
                continue

            fig, ax = plt.subplots(
                figsize=(7, 5)
            )

            for model in MODELS:
                data = subset[
                    subset["Model"] == model
                ].sort_values("Severity")

                ax.plot(
                    data["Severity"],
                    data["Recall"],
                    marker="o",
                    label=model,
                )

            ax.set_xlabel(
                "Corruption severity"
            )

            ax.set_ylabel(
                "Detection recall"
            )

            ax.set_ylim(0, 1.05)

            ax.set_title(
                f"{dataset}: {corruption}"
            )

            ax.legend()

            save_figure(
                fig,
                output,
                f"Severity_{dataset}_{corruption}",
            )


# ============================================================
# CYBERSECURITY THREAT MODEL
# ============================================================

def build_threat_model():
    return {
        "security_objective": (
            "Detect integrity deviations in ECG "
            "measurements."
        ),

        "protected_asset": (
            "ECG waveform data used in connected "
            "healthcare environments."
        ),

        "evaluated_scenarios": {
            "noise": (
                "Controlled additive signal contamination."
            ),
            "distortion": (
                "Controlled localized amplitude modification."
            ),
            "drift": (
                "Controlled baseline deviation."
            ),
        },

        "attack_attribution": False,

        "network_intrusion_detection": False,

        "clinical_validation": False,

        "live_iomt_deployment": False,

        "interpretation": (
            "The experiment measures detection of "
            "controlled ECG signal corruption. "
            "It does not establish whether an "
            "observed deviation was malicious."
        ),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run(args):
    np.random.seed(SEED)

    root = Path(args.out)

    if root.exists() and any(root.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty: {root}\n"
            "Choose a new output directory."
        )

    root = make_dir(root)

    figure_dir = make_dir(
        root / "figures"
    )

    paths = {
        "MIT_BIH": args.mit_dir,
        "PTB": args.ptb_dir,
        "INCART": args.incart_dir,
    }

    databases = {}

    independence_reports = []

    all_metrics = []
    all_predictions = []
    all_computational = []

    trained = {}

    inventory_summary = {}

    # --------------------------------------------------------
    # Load databases
    # --------------------------------------------------------

    for dataset, path in paths.items():
        print(
            f"\nLoading {dataset}"
        )

        rows, inventory, excluded = load_database(
            path,
            dataset,
        )

        databases[dataset] = rows
        save_patient_mapping_report(rows, dataset, root)

        inventory.to_csv(
            root / f"inventory_{dataset}.csv",
            index=False,
        )

        excluded.to_csv(
            root / f"excluded_{dataset}.csv",
            index=False,
        )

        inventory_summary[dataset] = {
            "included_recordings": len(inventory),
            "excluded_recordings": len(excluded),
            "groups": len(
                set(
                    row["group"]
                    for row in rows
                )
            ),
            "windows": len(rows),
        }

    # --------------------------------------------------------
    # Within-database evaluation
    # --------------------------------------------------------

    for dataset in DATASETS:
        print(
            f"\nWithin-database evaluation: {dataset}"
        )

        output = make_dir(
            root / "within_database" / dataset
        )

        (
            scaler,
            models,
            test_rows,
            independence,
        ) = train_database(
            dataset,
            databases[dataset],
            output,
        )

        independence_reports.append(
            independence
        )

        trained[dataset] = {
            "scaler": scaler,
            "models": models,
        }

        (
            metrics,
            predictions,
            computational,
        ) = evaluate_models(
            scaler,
            models,
            test_rows,
            "within_database",
            dataset,
            dataset,
            output,
        )

        all_metrics.append(metrics)
        all_predictions.append(predictions)
        all_computational.append(computational)

    # --------------------------------------------------------
    # Frozen external transfer
    # --------------------------------------------------------

    mit_scaler = trained[
        "MIT_BIH"
    ]["scaler"]

    mit_models = trained[
        "MIT_BIH"
    ]["models"]

    for target in [
        "PTB",
        "INCART",
    ]:
        print(
            f"\nExternal transfer: MIT_BIH -> {target}"
        )

        output = make_dir(
            root / "external_transfer" / target
        )

        (
            metrics,
            predictions,
            computational,
        ) = evaluate_models(
            mit_scaler,
            mit_models,
            databases[target],
            "external_transfer",
            "MIT_BIH",
            target,
            output,
        )

        all_metrics.append(metrics)
        all_predictions.append(predictions)
        all_computational.append(computational)

    # --------------------------------------------------------
    # Combine outputs
    # --------------------------------------------------------

    combined_metrics = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    combined_predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    combined_computational = pd.concat(
        all_computational,
        ignore_index=True,
    )

    combined_metrics.to_csv(
        root / "combined_metrics.csv",
        index=False,
    )

    combined_predictions.to_csv(
        root / "combined_predictions.csv",
        index=False,
    )

    combined_computational.to_csv(
        root / "computational_benchmark.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Dataset independence report
    # --------------------------------------------------------

    independence_df = save_csv(
        independence_reports,
        root / "dataset_independence_report.csv",
    )

    if not independence_df[
        "GroupDisjoint"
    ].all():
        raise RuntimeError(
            "Dataset group independence failed."
        )

    # --------------------------------------------------------
    # Metric reproducibility
    # --------------------------------------------------------

    print(
        "\nVerifying reported metrics"
    )

    verification = verify_metrics(
        combined_metrics,
        combined_predictions,
    )

    verification.to_csv(
        root / "metric_verification_report.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Confidence intervals
    # --------------------------------------------------------

    print(
        "\nCalculating confidence intervals"
    )

    confidence_intervals = (
        calculate_confidence_intervals(
            combined_predictions
        )
    )

    confidence_intervals.to_csv(
        root / "confidence_intervals.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Severity analysis
    # --------------------------------------------------------

    severity = severity_analysis(
        combined_predictions
    )

    severity.to_csv(
        root / "corruption_severity.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Recording-level FPR
    # --------------------------------------------------------

    recording_fpr = recording_fpr_analysis(
        combined_predictions
    )

    recording_fpr.to_csv(
        root / "recording_fpr.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Statistical comparisons
    # --------------------------------------------------------

    comparisons = paired_model_comparisons(
        recording_fpr
    )

    comparisons.to_csv(
        root / "statistical_comparisons.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    print(
        "\nGenerating publication figures"
    )

    generate_figures(
        combined_metrics,
        combined_predictions,
        severity,
        figure_dir,
    )

    # --------------------------------------------------------
    # Threat model
    # --------------------------------------------------------

    save_json(
        build_threat_model(),
        root / "threat_model.json",
    )

    # --------------------------------------------------------
    # Reproducibility protocol
    # --------------------------------------------------------

    protocol = {
        "title": TITLE,

        "random_seed": SEED,

        "target_sampling_frequency":
            TARGET_FS,

        "window_seconds":
            WINDOW_SECONDS,

        "max_windows_per_record":
            MAX_WINDOWS_PER_RECORD,

        "features":
            FEATURE_NAMES,

        "models":
            MODELS,

        "datasets":
            DATASETS,

        "corruptions":
            CORRUPTIONS,

        "nominal_calibration_fpr":
            TARGET_FPR,

        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,

        "bootstrap_batch":
            BOOTSTRAP_BATCH,

        "inference_repeats":
            INFERENCE_REPEATS,

        "metric_tolerance":
            METRIC_TOLERANCE,

        "training":
            "Clean observations only",

        "splitting":
            "Source-identity group-disjoint 60/20/20 with patient overlap audit",

        "external_transfer": (
            "Frozen MIT-BIH scaler, models, "
            "and calibration thresholds"
        ),

        "corruption_application": (
            "After filtering, normalization, "
            "and resampling"
        ),

        "evaluation_prevalence": (
            "One clean and nine corrupted "
            "observations per original window"
        ),

        "lead_selection": {
            "MIT_BIH": "MLII",
            "PTB": "II",
            "INCART": "II",
        },

        "inventory_summary":
            inventory_summary,

        "hardware":
            get_cpu_information(),

        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "wfdb": getattr(
                wfdb,
                "__version__",
                "unknown",
            ),
            "psutil": psutil.__version__,
        },

        "limitations": [
            "Controlled signal corruption only",
            "No malicious attack attribution",
            "No live IoMT deployment",
            "Source identities checked; no independent external identity registry audit",
            "INCART grouping uses source recording-to-patient mapping",
            "MLII and II are not identical leads",
            "Artificial evaluation prevalence is 90%",
            "Process RSS sampling is not exact peak memory",
            "Inference benchmark is not device deployment",
        ],
    }

    save_json(
        protocol,
        root / "protocol.json",
    )

    # --------------------------------------------------------
    # Final verification summary
    # --------------------------------------------------------

    final_summary = {
        "metric_verification_passed":
            bool(
                verification["Passed"].all()
            ),

        "group_independence_passed":
            bool(
                independence_df["GroupDisjoint"].all()
            ),

        "patient_independence_verified":
            bool(
                independence_df[
                    "PatientIndependenceVerified"
                ].all()
            ),

        "evaluation_configurations":
            int(
                combined_metrics[
                    [
                        "Experiment",
                        "Source",
                        "Target",
                    ]
                ].drop_duplicates().shape[0]
            ),

        "model_evaluation_rows":
            len(combined_metrics),

    }

    save_json(
        final_summary,
        root / "verification_summary.json",
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "ECG SIGNAL INTEGRITY FRAMEWORK COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        combined_metrics[
            [
                "Experiment",
                "Source",
                "Target",
                "Model",
                "AUROC",
                "AUPRC",
                "Recall",
                "FPR",
                "F1",
            ]
        ].to_string(index=False)
    )

    print(
        "\nMetric verification:",
        final_summary[
            "metric_verification_passed"
        ],
    )

    print(
        "Group independence:",
        final_summary[
            "group_independence_passed"
        ],
    )

    print(
        "Patient identity verification:",
        final_summary[
            "patient_independence_verified"
        ],
    )

    print(
        "\nResults directory:",
        root.resolve(),
    )


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible ECG signal-integrity "
            "monitoring framework"
        )
    )

    parser.add_argument(
        "--mit-dir",
        required=True,
    )

    parser.add_argument(
        "--ptb-dir",
        required=True,
    )

    parser.add_argument(
        "--incart-dir",
        required=True,
    )

    parser.add_argument(
        "--out",
        default="ECG_INTEGRITY_FINAL_RESULTS",
    )

    args = parser.parse_args()

    run(args)


if __name__ == "__main__":
    main()