# ECG Dataset Documentation

## Overview

The ECG Signal Integrity Framework evaluates lightweight
machine-learning approaches using three publicly available
electrocardiogram databases.

The datasets are distributed through PhysioNet.

Raw ECG recordings are not redistributed in this repository.

## 1. MIT-BIH Arrhythmia Database

### Source

https://physionet.org/content/mitdb/

### Description

The MIT-BIH Arrhythmia Database contains ambulatory ECG
recordings used extensively in cardiac signal-processing research.

The database contains 48 recordings sampled at 360 Hz.

### Local Directory Structure

```text
mitdb/
├── 100.hea
├── 100.dat
├── 100.atr
├── 101.hea
├── 101.dat
├── 101.atr
└── ...
```

### Patient Grouping

Recording identifiers are used as grouping identifiers,
with the documented exception that recordings 201 and 202
originate from the same subject.

These recordings are assigned to one subject group.

### Processing

- Configured lead: MLII
- Target sampling frequency: 250 Hz
- Window duration: 5 seconds
- Group-disjoint training, calibration, and testing

Recordings without the required lead are excluded.

The final experiment processed 46 MIT-BIH recordings.

---

## 2. PTB Diagnostic ECG Database

### Source

https://physionet.org/content/ptbdb/

### Description

The PTB Diagnostic ECG Database contains diagnostic
electrocardiogram recordings from multiple subjects.

The database contains 549 recordings from 294 subjects.

### Local Directory Structure

```text
ptbdb/
├── patient001/
│   ├── ...
├── patient002/
│   ├── ...
├── patient003/
│   ├── ...
└── ...
```

### Patient Grouping

The original PhysioNet patient-folder identifiers are used
to establish patient-group-disjoint partitions.

All recordings belonging to the same patient folder are
assigned to the same experimental partition.

### Processing

- Configured lead: II
- Target sampling frequency: 250 Hz
- Window duration: 5 seconds
- Patient-folder-disjoint evaluation

The final experiment included recordings from 290
patient folders.

---

## 3. INCART 12-lead Arrhythmia Database

### Source

https://physionet.org/content/incartdb/

### Description

The INCART database contains 75 ECG recordings associated
with 32 patient groups.

The database provides recording-to-patient identity
information.

### Local Directory Structure

```text
incartdb/
├── files-patients-diagnoses.txt
├── ANNOTATORS
├── I01.hea
├── I01.dat
├── I01.atr
├── I02.hea
├── I02.dat
├── I02.atr
└── ...
```

### Patient Identification

Patient identities are obtained from:

`files-patients-diagnoses.txt`

The mapping file associates recording identifiers with
patient identifiers.

For example:

```text
patient 1
I01 I02

patient 2
I03 I04 I05
```

The framework validates:

1. All 75 recording identifiers.
2. All 32 patient groups.
3. Unique recording-to-patient assignments.
4. No patient-group overlap across partitions.

### Processing

- Configured lead: II
- Target sampling frequency: 250 Hz
- Window duration: 5 seconds
- Patient-group-disjoint evaluation

---

## 4. Dataset Partitioning

The framework uses three mutually exclusive partitions:

- Training
- Calibration
- Testing

The intended split proportions are approximately:

- 60% training
- 20% calibration
- 20% testing

The actual numbers of groups and windows may differ because
partitioning is performed at the group level.

### Final Verified Group Counts

| Database | Training | Calibration | Testing |
|---|---:|---:|---:|
| MIT-BIH | 27 | 9 | 9 |
| PTB | 174 | 58 | 58 |
| INCART | 19 | 6 | 7 |

The final automated verification reported zero group overlap
and zero recording overlap.

---

## 5. Data Integrity Verification

The framework verifies:

- Consistent recording-to-patient assignments
- Group-disjoint partitions
- Recording-disjoint partitions
- Source-supported patient identifiers
- Metric consistency

The corresponding verification reports are available
in the `results/` directory.

---

## 6. Data Availability

The original ECG databases must be obtained directly
from PhysioNet.

This repository does not redistribute raw ECG signals,
annotation files, or other original database content.

Users are responsible for complying with the applicable
dataset licenses, attribution requirements, and usage terms.

---

## 7. Important Limitations

Patient-group independence is established using the
source-supported identity information available for each
database.

The datasets differ in acquisition equipment, sampling
frequency, lead configuration, recording duration, and
subject characteristics.

These differences may affect cross-database generalization.

The experiments evaluate controlled synthetic signal
corruption and do not establish detection of confirmed
real-world cyberattacks.
