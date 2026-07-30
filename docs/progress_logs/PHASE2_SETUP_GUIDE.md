# Phase 2 Setup Guide

## Step 1 — Python Environment

### Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate          # Windows
```

### Install all dependencies
```bash
pip install -r requirements.txt
```

### Verify
```bash
python verify_env.py
```
All lines should show `[OK]`. The script also checks PyTorch CPU thread count — you need 12 threads (i7-8700 has exactly this).

---

## Step 2 — Create the data directory
Create this folder structure inside the project directory before downloading:
```
data/
  nsl-kdd/
  unsw-nb15/
  awid/
```

---

## Step 3 — Dataset Downloads

### NSL-KDD (direct download, no registration)
1. Go to: https://www.unb.ca/cic/datasets/nsl.html
2. Download **KDDTrain+.txt** and **KDDTest+.txt**
3. Place both in `data/nsl-kdd/`

What to expect:
- KDDTrain+.txt — ~125,973 rows, 43 columns (41 features + label + difficulty score)
- KDDTest+.txt — ~22,544 rows, same format
- 5 coarse classes: Normal, DoS, Probe, R2L, U2R
- Test set contains 17 attack subtypes not seen in training (paper's main challenge)

> Do NOT use KDD99 (the original 1999 dataset). NSL-KDD removes duplicates and is the correct version.

---

### UNSW-NB15 (form-based, free)
1. Go to: https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Fill the access request form (name, institution, intended use)
3. Download the **CSV files** — specifically:
   - `UNSW_NB15_training-set.csv`
   - `UNSW_NB15_testing-set.csv`
4. Place in `data/unsw-nb15/`

What to expect:
- ~175,341 training rows, ~82,332 test rows
- 49 columns including labels (48 features + attack category)
- 9 attack classes + Normal: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms

> If the site offers multiple CSV part files (UNSW-NB15_1.csv through _4.csv), download all four and place them in the same folder. The verify script handles both formats.

---

### AWID (registration required)
1. Go to: https://icsdweb.aegean.gr/awid/
2. Register for a free account with your University of Oulu email
3. Download the **AWID-ATK** dataset (the attack version, not the reduced one)
   - Look for train and test CSV files
4. Place all CSV files in `data/awid/`

What to expect:
- 154 raw features (WiFi packet headers + payload features)
- 3 attack classes: Injection, Impersonation, Flooding (+ Normal)
- After pre-processing this shrinks to 49 (cleaning dominates — many MAC/IP/port columns dropped)

> AWID registration can take 1-2 days if manually approved. Start this first.

---

## Step 4 — Verify datasets
```bash
python verify_datasets.py
```
All three datasets should show `[OK]`. If any file is missing or unreadable, the script will tell you exactly what is wrong and where it expected to find the file.

---

## Step 5 — Source the key papers

### Mnih et al. 2016 (A3C) — free
Search on arXiv: "Asynchronous Methods for Deep Reinforcement Learning"
Direct: https://arxiv.org/abs/1602.01783

### Neggaz et al. 2020 (HGSO) — may require access
Full title: "Solving the IEEE CEC2017 competition problems using Henry gas solubility optimization"
Try:
1. Google Scholar search for the title
2. ResearchGate (often has free PDF)
3. Your university library proxy (University of Oulu has IEEE access)

This paper has no source code. You will reimplement HGSO from its pseudocode in Phase 4.

---

## Phase 2 Checklist

- [ ] Virtual environment created and activated
- [ ] `pip install -r requirements.txt` completed
- [ ] `python verify_env.py` — all OK
- [ ] `data/` directory structure created
- [ ] NSL-KDD downloaded and placed in `data/nsl-kdd/`
- [ ] UNSW-NB15 downloaded and placed in `data/unsw-nb15/`
- [ ] AWID registration submitted (may take 1-2 days)
- [ ] AWID downloaded and placed in `data/awid/`
- [ ] `python verify_datasets.py` — all OK
- [ ] Mnih et al. 2016 read
- [ ] Neggaz et al. 2020 sourced and read
