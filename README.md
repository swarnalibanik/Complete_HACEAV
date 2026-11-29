# HACEAV: Codebase for ACM IUI 2027

This repository contains the experimental source code for:
**"HACEAV: Human-AI Collaborative Emotion Annotation for Videos" (ACM IUI 2027)**.

> **Data Availability Note:** Due to Institutional Review Board (IRB) and participant consent restrictions, no participant datasets (raw or processed CSVs) or pre-trained model files are included in this repository. All scripts contain the complete model architectures, training/evaluation pipelines, and baselines.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
│
├── offline/                                 <-- Study I: Offline Personalization (Section 6)
│   ├── table_4_main_comparison/             <-- Table 4: HACEAV & Baselines (42 participants)
│   │   ├── proposed_method/
│   │   │   └── videocon_AL_v1.py            <-- HACEAV active learning pipeline
│   │   └── baselines/
│   │       ├── Generalized/                 <-- FAS_LOSO.py, GPS_Generalized.py, OPS_opportunistic.py
│   │       ├── Personalized/                <-- MREAS.py, PAS.py, RAS.py, RAS2.py, REAS_Retrospective.py
│   │       └── Human_Centered_AI/           <-- FHAS-Active_learning.py, RNN_GRU_CNN_Active_learning.py
│   ├── table_5_feature_ablations/           <-- Table 5: Feature Modality Ablation (Section 6.2.5)
│   │   └── ablations.py
│   └── querying_strategy_comparison/        <-- Study I Querying Strategy Ablations
│       ├── entropy_sampling.py
│       └── margin_sampling.py
│
└── online/                                  <-- Study II: Controlled Deployment (Section 7)
    ├── table_6_deployment/                  <-- Table 6: Deployment Evaluation (12 participants)
    │   ├── proposed_method/
    │   │   └── run_online_haceav.py         <-- Full Study II HACEAV pipeline (Least-Confidence, θ = 0.80)
    │   └── baselines/
    │       ├── Generalized/                 <-- FAS_LOSO.py, GPS_Generalized.py, OPS_opportunistic.py, OPS_codes/
    │       ├── Personalized/                <-- MREAS.py, PAS.py, RAS.py, REAS_Retrospective.py
    │       └── Human_Centered_AI/           <-- FHAS-Active_learning.py, RNN_GRU_CNN_Active_learning.py
    └── querying_strategy_comparison/        <-- Study II Querying Strategy Ablations
        ├── train_base_model.py              <-- Base LSTM(50) training on 30 non-Study-II participants
        ├── run_online_entropy.py            <-- Online Shannon entropy simulation (θ = 0.30)
        └── run_online_margin.py             <-- Online Margin sampling simulation (θ = 0.80)
```

---

## Environment Setup

```bash
pip install -r requirements.txt
```
Required packages: `numpy>=1.23.0`, `pandas>=1.5.0`, `scipy>=1.9.0`, `scikit-learn>=1.1.0`, `tensorflow>=2.10.0`, `matplotlib>=3.6.0`.

---

## 1. Offline Experiments (`offline/` — Study I, Section 6)

Study I evaluates 42 participants under a chronological three-stage per-participant split:
- **Seed training:** Videos 1–2 (pooled base LSTM model)
- **Personalization / Retraining:** Videos 3–6 (user-specific copy updated via confidence-gated querying, $\theta = 0.80$, sequence length $W = 3$)
- **Testing:** Videos 7–8 (frozen personalized model, no further updates)

### A. Table 4: Main Comparison (`offline/table_4_main_comparison/`)
* **Proposed Method (HACEAV):** `proposed_method/videocon_AL_v1.py`
* **Generalized Baselines (LOSO on Videos 7–8):** `baselines/Generalized/FAS_LOSO.py`, `GPS_Generalized.py`, `OPS_opportunistic.py`
* **Personalized Baselines (Trained on Videos 1–6, tested on Videos 7–8):** `baselines/Personalized/RAS.py`, `MREAS.py`, `PAS.py`, `REAS_Retrospective.py`
* **Human-AI Collaborative Baselines:** `baselines/Human_Centered_AI/FHAS-Active_learning.py`, `RNN_GRU_CNN_Active_learning.py`

### B. Table 5: Feature Ablations (`offline/table_5_feature_ablations/`)
* `ablations.py`: Evaluates Physiological, Stimulus, and Persistent Emotion feature groups individually and in combination using an 80–20 sequential split (Section 6.2.5).

### C. Offline Querying Strategy Comparison (`offline/querying_strategy_comparison/`)
* `entropy_sampling.py`: Normalized Shannon entropy querying ($\theta = 0.30$) on the Study I 2/4/2 pipeline.
* `margin_sampling.py`: Margin ($P_{\text{top-1}} - P_{\text{top-2}}$) querying ($\theta = 0.80$) on the Study I 2/4/2 pipeline.

---

## 2. Online Experiments (`online/` — Study II, Section 7)

Study II evaluates real-time deployment on 12 returning participants using a frozen configuration ($\theta = 0.80, W = 3$):
- **Base Model:** Trained exclusively on Videos 1–2 of the 30 Study I participants who did not participate in Study II.
- **Deployment Split (per participant):** First 4 videos used for end-of-video batch retraining; final 4 videos used for frozen evaluation against historical reference annotations.

### A. Table 6: Deployment Evaluation (`online/table_6_deployment/`)
* **Proposed Method (HACEAV):** `proposed_method/run_online_haceav.py` runs the full Study II deployment pipeline using Least-Confidence querying ($\max_c P(c) < 0.80$) and outputs Accuracy, Macro-F1, Macro-AUC, and probing rates across the final 4 watch-order videos.
* **Deployment Baselines:** `baselines/Generalized/`, `baselines/Personalized/`, and `baselines/Human_Centered_AI/`.

### B. Online Querying Strategy Comparison (`online/querying_strategy_comparison/`)
* `train_base_model.py`: Trains the 30-participant base LSTM model.
* `run_online_entropy.py`: Simulates the Study II deployment loop with Shannon entropy querying ($\theta = 0.30$).
* `run_online_margin.py`: Simulates the Study II deployment loop with Margin sampling querying ($\theta = 0.80$).

