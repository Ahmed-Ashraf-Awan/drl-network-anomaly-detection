# Project Context — DRL Abnormal Traffic Detection Reimplementation

**Who:** Ahmed Awan, MS student, University of Oulu. 2-month mandatory internship, started week of 2026-06-01.  
**Goal:** Reimplement the paper below from scratch and reproduce its results.  
**Current status:** Phase 1 complete (paper read, presentation delivered). Starting Phase 2.

---

## The Paper

**Title:** Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning  
**Authors:** Dong, Xia, Wang  
**Venue:** IEEE Wireless Communications, June 2024  
**PDF:** `C:\Study\Oulu MS\Uni\Uni Internship 2026\Uni Internship 2026\Network_Abnormal_Traffic_Detection_Framework_Based_on_Deep_Reinforcement_Learning.pdf`

---

## Pipeline (4 stages)

```
Data Collection → Pre-processing → HGSO Feature Selection → A3CAD Detection
```

---

## Datasets

| Dataset   | Year      | Raw Features | After Pre-processing | After HGSO | Attack Classes                          |
|-----------|-----------|--------------|----------------------|------------|-----------------------------------------|
| NSL-KDD   | 1998/2009 | 41           | 122                  | 91         | Normal, DoS, Probe, R2L, U2R (+ 17 unknown subtypes in test set only) |
| UNSW-NB15 | 2015      | 48           | 204                  | 164        | 9 types, no unknowns                    |
| AWID      | 2015      | 154          | 49                   | 29         | 3 types (WiFi, real capture)            |

**Download links:**
- NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html (KDDTrain+.txt, KDDTest+.txt)
- UNSW-NB15: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- AWID: https://icsdweb.aegean.gr/awid/ (requires free registration with University of Aegean)

---

## Pre-processing

Three operations applied to all datasets:

1. **Max-min normalisation** — all continuous features scaled to [0, 1]  
   Formula: x_norm = (x − x_min) / (x_max − x_min)

2. **One-hot encoding** — categorical text features converted to binary columns  
   Example: protocol (TCP/UDP/ICMP) → 3 binary columns  
   This is why NSL-KDD goes from 41 to 122 features.

3. **Data cleaning** — remove: columns with too many nulls, constant-value columns, IP/port address columns (unique per connection, unlearnable)  
   This is why AWID shrinks from 154 to 49 (cleaning dominates over encoding).

**Validation checkpoints:** After pre-processing, feature counts must match exactly: NSL-KDD=122, UNSW-NB15=204, AWID=49.

---

## HGSO Feature Selection

**Henry Gas Solubility Optimisation** — metaheuristic inspired by Henry's Law (gas solubility in liquids).

- Binary search space: each feature is either selected (1) or discarded (0)
- No gradient possible on binary inputs — gradient methods cannot be used here
- Fitness evaluator: KNN (K-Nearest Neighbours) classifier from scikit-learn
- Maintains a population of candidate feature subsets, evolves toward best combination
- Reference paper: Neggaz et al. 2020 — **no source code released**

**Output feature counts (must match):** NSL-KDD=91, UNSW-NB15=164, AWID=29

**Why HGSO matters:** A3CAD without HGSO scores 82.00% F1 on NSL-KDD. With HGSO: 84.13%. The 2.13% gain is entirely from feature selection.

---

## A3CAD Model

### DMNN Architecture (Deep Maxout Neural Network)

```
Input(91)
  → Dense(100, ReLU)
  → Dense(100, ReLU)
  → Dense(100, Maxout + Dropout 0.2)
  → Dense(100, Maxout + Dropout 0.2)
  → Output(5, softmax)
```

- **Maxout:** each neuron computes max(w1·x + b1, w2·x + b2) — takes the larger of two competing weighted sums. Prevents dying ReLU. Doubles parameter count in those layers.
- **Dropout 0.2** only in Maxout layers — prevents overfitting. Not in ReLU layers (no overfitting risk there).
- **Output classes:** Normal, DoS (Denial of Service), Probe, R2L (Remote to Local), U2R (User to Root)

### A3CAD = A3C + 3 innovations

**Base:** Asynchronous Advantage Actor-Critic (A3C) — Mnih et al. 2016

**Actor network:** classifies (outputs probability distribution over 5 classes)  
**Critic network:** evaluates (outputs single state-value number Vt)  
**Advantage:** At = Rt − Vt (actual reward minus expected — if positive, the action was better than expected)

**The 3 innovations over standard A3C:**

1. **Entropy exploration term in actor loss**  
   Prevents overconfidence. Standard A3C locks onto known patterns; this term penalises near-100% confidence and keeps the model open to classifying novel/unknown attack variants.

2. **Log-steps convergence term in critic loss**  
   log(steps) grows slowly early, faster later → automatic transition from cautious early updates to aggressive late updates. No manual learning rate schedule needed.

3. **DMNN architecture** (Maxout + Dropout) replacing standard MLP.

**Loss functions:**
- L_Actor = −(1/n) Σ log π(a*_t,i) × At + β × Σ p(s_t,i) × log p(s_t,i)
- L_Critic = (1/n) Σ A_t,i × log(n_t,i + 1)

### Multi-agent Setup

- 12 parallel CPU threads (matches Intel i7-8700: 6-core/12-thread)
- Each agent accumulates gradients locally → pushes to shared global network asynchronously
- All agents share one global network weight set
- No GPU required — parallelism through CPU threads

### Hyperparameters (Adam optimiser)

lr=0.001, β1=0.9, β2=0.999, ε=1e-8, mini-batch sampling

---

## Target Results to Reproduce

| Dataset   | Accuracy | F1-Score | Notes                          |
|-----------|----------|----------|--------------------------------|
| NSL-KDD   | 84.13%   | 84.00%   | Hardest — 17 unknown subtypes  |
| UNSW-NB15 | 92.51%   | —        |                                |
| AWID      | 99.21%   | —        | Easiest — 3 attack types only  |

**Baseline comparisons (NSL-KDD F1):** DQL=75.28%, DRL-IDS=75.43%, IA3C=80.09%, A3CAD (no HGSO)=82.00%, A3CAD+HGSO=84.00%  
A3CAD is also faster than IA3C in training and test time.

**Known weaknesses:** R2L and U2R detection is poor — class imbalance (U2R = 0.04% of samples). This is acknowledged in the paper as a limitation.

---

## 6-Phase Reimplementation Plan

| Phase | Weeks  | Task                              | Status       |
|-------|--------|-----------------------------------|--------------|
| 1     | Week 1 | Paper familiarisation + supervisor presentation | ✅ COMPLETE |
| 2     | Week 2 | Environment setup + dataset download + read key papers | ⬜ NEXT |
| 3     | Wk 3-4 | Pre-processing pipeline           | ⬜           |
| 4     | Wk 4-6 | HGSO implementation [CRITICAL PATH] | ⬜         |
| 5     | Wk 6-7 | DMNN + A3CAD implementation       | ⬜           |
| 6     | Wk 8   | Evaluation — reproduce Tables 1-3 | ⬜           |

**Critical path is Phase 4.** HGSO must be built from scratch with no reference code. Delays here cascade downstream.

### Phase 2 Checklist (current week)
- [ ] Python environment: PyTorch or TensorFlow, NumPy, Pandas, scikit-learn
- [ ] Download NSL-KDD, verify sample counts and class distributions
- [ ] Download UNSW-NB15, verify
- [ ] Download AWID (register first), verify
- [ ] Read Mnih et al. 2016 (A3C paper)
- [ ] Read Neggaz et al. 2020 (HGSO paper — need to source this)

---

## Hardware Requirements

- CPU: Intel i7-8700 or equivalent (6-core / 12-thread minimum — agent count = thread count)
- RAM: 16 GB
- GPU: not required

---

## Key Papers to Read

1. **Mnih et al. 2016** — "Asynchronous Methods for Deep Reinforcement Learning" (A3C original)
2. **Neggaz et al. 2020** — HGSO paper (exact title: "Solving the IEEE CEC2017 competition problems using Henry gas solubility optimization" — confirm with search)

---

## Existing Files in This Project

```
C:\Study\Oulu MS\Uni\Uni Internship 2026\Uni Internship 2026\
├── Network_Abnormal_Traffic_Detection_Framework_Based_on_Deep_Reinforcement_Learning.pdf
│   └── Source paper
├── DRL_Abnormal_Traffic_Detection.pptx
│   └── 14-slide supervisor presentation (delivered Week 1)
│       Slides 11-12: Reimplementation plan (Part 1 and Part 2)
│       Slide 13: Resources | Slide 14: Summary
├── Presentation_Script.md
│   └── Speaking script for all 14 slides + 5 likely Q&A answers
├── paper_mindmap.html
│   └── Interactive mind map of the paper (open in browser)
└── PROJECT_CONTEXT.md
    └── This file
```

---

## How to Use This File

Paste the full contents of this file at the start of a new chat. The assistant will have all necessary context to help with any phase of the reimplementation without re-explanation.

Update the Phase table status column and Phase 2 checklist as you progress.
