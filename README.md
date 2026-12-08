# EEG pipeline: Alzheimer's disease, frontotemporal dementia and healthy controls

Code for the Methodology of the paper (Phase 1: OpenNeuro dataset ds004504). It implements the steps in
Sections 3.4 to 3.8: windowing, spectral / connectivity / complexity features, classical models and EEGNet,
patient-independent validation, participant-level metrics, bootstrap intervals, the leakage test (E2),
reduced channel sets (E3) and simple interpretation outputs (E4).

## 1. Setup (Python 3.11)

```
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones to quote in the paper: Python 3.11, NumPy 1.26.4, SciPy 1.13.1,
pandas 2.2.2, scikit-learn 1.5.2, MNE-Python 1.8.0, XGBoost 2.1.1, PyTorch 2.4.1.

## 2. Get the data (snapshot 1.0.2, the version cited in the dataset paper)

```
npm install -g @openneuro/cli
openneuro download --snapshot 1.0.2 ds004504 data/ds004504
```

(or use DataLad: `datalad install https://github.com/OpenNeuroDatasets/ds004504.git`, then `git checkout 1.0.2`).
The folder must contain `participants.tsv` (columns participant_id, Gender, Age, Group, MMSE) and
`derivatives/sub-XXX/eeg/*.set`. Group codes: A = AD, F = FTD, C = healthy controls.

## 3. Run

```
python 01_extract_features.py --data data/ds004504 --out work        # step 1: windows + features (cache in work/)
python 02_run_experiments.py --work work --scheme both                # E1 + E2: patient-wise vs leaky split
python 02_run_experiments.py --work work --scheme grouped --channels 8   # E3: 8 channels
python 02_run_experiments.py --work work --scheme grouped --channels 4   # E3: 4 frontal channels
python 02_run_experiments.py --work work --scheme loso --tasks AD_vs_CN --models rf logreg   # leave-one-subject-out
python 03_eegnet.py --work work --tasks AD_vs_CN --repeats 3          # deep model (needs PyTorch)
python 04_group_means.py --work work                                  # E4: group-mean band-power maps
python 05_compare_models.py --work work --task AD_vs_CN --a rf --b logreg   # paired bootstrap comparison
```

Quick test without the real data: `python 01_extract_features.py --synthetic --out work_synth`, then run step 2
on `--work work_synth` (the synthetic signals only check that the code runs; results have no meaning).

Useful options of step 2: `--repeats` (default 10), `--outer` (5), `--inner` (3), `--train-windows` (100 windows
per participant for training), `--bootstrap` (2000), `--jobs` (CPU cores for the random forest and XGBoost),
`--models`, `--tasks`. The full run (4 tasks, 7 models, 10 repeats) takes a long time; start with
`--repeats 2 --models logreg rf` and a single task.

## 4. What the code does (and the matching numbers in the paper)

| Item | Setting |
| --- | --- |
| Input | derivatives of ds004504 (band-pass 0.5 to 45 Hz, re-reference, ASR and ICA done by the dataset authors); resampled from 500 Hz to 128 Hz |
| Windows | 4 s, 50 % overlap (512 samples) |
| Spectral features | Welch PSD (2-s Hann segments, 50 % overlap); relative power in delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz; theta/alpha ratio; peak alpha frequency; spectral entropy; aperiodic offset and exponent (line fit of log power vs log frequency, 2-40 Hz) |
| Connectivity | PLV per band (4th-order zero-phase Butterworth band-pass, Hilbert transform), averaged inside 15 regional blocks; set `CONNECTIVITY = ("plv", "wpli")` in `config.py` to add wPLI |
| Complexity | Hjorth activity (log), mobility, complexity; Katz fractal dimension; permutation entropy (order 3) |
| Scaling and feature selection | inside each training fold: z-score, then F-test keeping the 60 best features (linear and kernel models) |
| Models | majority class, confound model (age and sex), L2 logistic regression, linear SVM (calibrated), RBF SVM, random forest, XGBoost, EEGNet |
| Validation | repeated stratified group 5-fold (10 repeats), inner 3-fold group CV for tuning, optional leave-one-subject-out |
| Participant score | mean of the class probabilities over the participant's windows |
| Metrics | balanced accuracy, sensitivity, specificity, F1, MCC, AUROC (macro one-vs-rest for 3 classes), per-class recall |
| Uncertainty | 95 % percentile interval from resampling participants 2,000 times (on probabilities averaged over repeats) |

## 5. Outputs (`<work>/results/`)

`summary_<scheme>_<channels>ch.csv` (all metrics, mean and SD over repeats, intervals), `leakage_comparison.csv`
(patient-wise vs leaky window-level balanced accuracy), `predictions_*.csv` (one row per participant, including
`error_rate_over_repeats`), `importance_rf_*.csv`, `group_means_relpower.png/.csv`.

## 6. What has and has not been tested

Tested on synthetic recordings: steps 1, 2, 4 and 5 (feature extraction, cross-validation, leakage test, reduced
channels, leave-one-subject-out, metrics, bootstrap). Not run where this package was prepared, because the packages
were not available: the MNE loader in `eeg_io.load_signal` and `clean_raw`, XGBoost, and `03_eegnet.py`
(PyTorch). They are short, but expect to fix small errors the first time you run them on the real data, and check
that the channel names in your `.set` files match `config.CHANNELS`.

## 7. Notes and limits

- Connectivity features need the full montage, so they are left out of the 8- and 4-channel experiments.
- The leave-one-subject-out run repeats the inner tuning for every participant and is slow; run it for one model.
- Window caps (`--train-windows`, `--leaky-windows`) make training faster; report them in the paper if you change them.
- Do not use MMSE as a feature. It is read only to describe the cohort.
