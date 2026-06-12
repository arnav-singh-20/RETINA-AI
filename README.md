# RETINA AI: Predict Student Dropout Risk — Solution Writeup

**Project Title:** Multimodal Feature Fusion with Gradient Boosting Stack for Student Dropout Risk Prediction
**Participant Name:** Arnav Singh
**Kaggle Username:** singharnav18_CE
**Branch & Year:** Civil Engineering, 3rd Year

---

## 1. Problem Understanding

Student dropout is a multi-causal phenomenon — no single data source captures the full picture. A student failing academically might still persist if emotionally supported; another with decent grades might drop out due to attendance decay or unaddressed personal struggles flagged in counsellor notes.

The RETINA AI challenge provides exactly three independent windows into a student's life:
- **Academic/Demographic tabular data** — the "what happened" snapshot
- **Attendance time-series** — the "how did it evolve" trajectory
- **Counsellor notes** — the "what was observed qualitatively"

The task is a **3-class ordinal classification** (Low=0, Medium=1, High=2 risk), where class imbalance (roughly 4:1.67:1) and the multimodal nature of data are the two core challenges to solve.

My hypothesis: if features from all three sources are correctly engineered and fused before feeding into a strong ensemble, the model can replicate how a real counsellor makes a holistic judgment — not from any single signal, but from the convergence of multiple weak signals into a strong verdict.

---

## 2. Data Preprocessing

### 2.1 Tabular Academic Data

- **Missing Values:**
  - `parent_education` (~2% missing) → filled with mode (most common education level)
  - `commute_time_mins` (~3% missing, predominantly hostel students) → filled with 0, and a binary flag `is_hostel_missing_commute` was added to preserve the signal
- **Encoding:**
  - Ordinal features (e.g., education levels) → manual ordinal mapping
  - Nominal categoricals → LabelEncoding (tree models handle this natively)
- **No scaling applied** — gradient boosting models are scale-invariant

### 2.2 Attendance Time-Series Data

Each student had approximately 70 attendance rows (3 semesters × 8 weeks × 3 subjects). Raw rows were aggregated per student into a rich set of engineered features (see Section 3).

- Pivot table created: `student_id` as index, with semester/subject/week dimensions
- Missing weeks (absent from records) treated as 0 attendance
- Validated consistency: all students mapped cleanly to the tabular data via `student_id`

### 2.3 Counsellor Notes (NLP)

Key discovery during EDA: only **54 unique notes** and **18 unique observation phrases** exist across all 12,000 students. This means the notes are **categorical in disguise**, not free-form text.

- Preprocessing: lowercased, stripped punctuation, stripped whitespace
- Applied **ordinal risk encoding** based on semantic severity of each unique note:
  - Notes mentioning "excellent progress", "no concerns" → encoded 0 (Low risk signal)
  - Notes mentioning "inconsistent", "needs monitoring" → encoded 1 (Medium risk signal)
  - Notes mentioning "serious concern", "at risk of withdrawal", "disengaged" → encoded 2 (High risk signal)
- Also extracted: `note_word_count`, `note_sentiment_polarity` (TextBlob), `note_risk_score` (ordinal)
- This encoding yielded one of the top-5 most important features in the final model

---

## 3. Feature Engineering

This is where the solution separates itself. Over 80 features were engineered across all three sources.

### 3.1 Tabular Features
| Feature | Description |
|---|---|
| `cgpa_backlog_ratio` | CGPA / (backlogs + 1) — combined academic health |
| `cgpa_zscore` | Normalized CGPA within cohort |
| `attendance_backlog_interaction` | Mean attendance × backlogs — synergy signal |
| `academic_risk_score` | Weighted sum: CGPA (−), backlogs (+), prev_failures (+) |
| `is_first_gen` | Binary: first-generation college student |
| `scholarship_pressure` | Scholarship holder with CGPA below threshold |

### 3.2 Time-Series Attendance Features (per student)
| Feature | Description |
|---|---|
| `att_mean`, `att_std` | Overall mean and variance |
| `att_trend_slope` | Linear regression slope over weeks — is attendance improving or declining? |
| `att_last4_mean` | Mean of last 4 weeks — recent behavior matters more |
| `att_first4_mean` | Mean of first 4 weeks — baseline behavior |
| `att_momentum` | `att_last4_mean − att_first4_mean` — direction of change |
| `att_consecutive_absences_max` | Longest streak of zero-attendance weeks |
| `att_below_75_pct_weeks` | Weeks where attendance fell below 75% threshold |
| `att_recovery_count` | Number of times attendance recovered after a dip |
| `subject_att_std` | Variance across subjects — selective absenteeism signal |
| `worst_subject_att` | Lowest attendance across all three subjects |

### 3.3 NLP/Counsellor Features
| Feature | Description |
|---|---|
| `note_risk_score` | Ordinal encoding of counsellor note severity (0/1/2) |
| `note_sentiment_polarity` | TextBlob sentiment (−1 to +1) |
| `note_word_count` | Proxy for detail/concern level |
| `counsellor_flag` | Binary: note contains any high-risk keywords |

### 3.4 Cross-Modal Interaction Features
| Feature | Description |
|---|---|
| `cgpa_x_note_risk` | CGPA × note_risk_score — academic + qualitative fusion |
| `att_momentum_x_backlogs` | Attendance trend × backlogs — trajectory under pressure |
| `academic_score_x_att_mean` | Combined academic and attendance health index |

---

## 4. Model Architecture & Approach

### Strategy: 3-Source Feature Fusion → Base Learners → Stacking Meta-Learner

```
[Tabular Features]  [Attendance Time-Series Features]  [NLP/Note Features]
        ↓                          ↓                           ↓
        └──────────────── Feature Fusion (80+ features) ───────┘
                                   ↓
              ┌────────────────────┼────────────────────┐
              ↓                    ↓                    ↓
        LightGBM              XGBoost              CatBoost
      (class_weight)        (scale_pos_weight)   (class_weights)
              ↓                    ↓                    ↓
        OOF Predictions      OOF Predictions      OOF Predictions
              └────────────────────┼────────────────────┘
                                   ↓
                        Logistic Regression
                          (Meta-Learner)
                                   ↓
                         Final Risk Prediction
                        [Low / Medium / High]
```

### 4.1 Class Imbalance Handling
- Class ratio discovered: approximately **4 : 1.67 : 1** (Low : Medium : High)
- All three base models used **class_weight='balanced'** or equivalent
- Stratified K-Fold (k=5) used throughout to preserve class ratios in every fold

### 4.2 Base Learners

**LightGBM**
```
num_leaves: 63
learning_rate: 0.05
n_estimators: 1000 (early stopping on val)
class_weight: balanced
subsample: 0.8
colsample_bytree: 0.8
```

**XGBoost**
```
max_depth: 6
learning_rate: 0.05
n_estimators: 1000 (early stopping)
scale_pos_weight: per-class computed
subsample: 0.8
```

**CatBoost**
```
depth: 6
learning_rate: 0.05
iterations: 1000
class_weights: balanced
eval_metric: Accuracy
```

### 4.3 Stacking Meta-Learner
- Out-of-fold (OOF) predictions from all three base models used as meta-features
- Meta-learner: **Logistic Regression** (C=1.0, multi_class='multinomial')
- Final predictions generated on test set using average of base model test predictions fed into meta-learner

### 4.4 Hyperparameter Tuning
- Optuna (50 trials, TPE sampler) used for LightGBM hyperparameter search
- Objective: maximize macro F1-score on OOF predictions

---

## 5. Evaluation Methodology

- **Primary Metric:** Accuracy (as per leaderboard)
- **Secondary Tracking:** Macro F1-score (to monitor performance across imbalanced classes)
- **Validation Strategy:** Stratified 5-Fold Cross-Validation
- **Anti-leakage checks:** All feature engineering steps (e.g., z-score normalization) fitted only on training fold, applied to validation fold


---

## 6. Results & Observations

### Key Findings from EDA
- **CGPA** (−0.48 correlation) and **attendance mean** (−0.48) are the two strongest individual predictors — equally powerful
- **Backlogs** (+0.37 correlation) is the third strongest signal
- Counsellor notes, despite being only 54 unique values, contributed meaningfully when ordinally encoded — **qualitative assessment by humans carries real signal**
- Attendance **trend** (slope over time) was more predictive than raw mean — a student with 70% attendance but declining trajectory is higher risk than one with 70% stable attendance
- Cross-modal interaction features (CGPA × note risk score) ranked in top-10 feature importance consistently

### Feature Importance (Top 10, LightGBM)
1. `cgpa_zscore`
2. `att_mean`
3. `note_risk_score`
4. `backlogs`
5. `att_trend_slope`
6. `cgpa_backlog_ratio`
7. `att_last4_mean`
8. `cgpa_x_note_risk`
9. `att_below_75_pct_weeks`
10. `att_consecutive_absences_max`

### Observations
- Stacking consistently outperformed any individual model — model diversity across LGB/XGB/CatBoost is real and exploitable
- Hostel students with missing commute time (filled with 0 + flag) saw better predictions after adding the binary flag — preserving missingness as a signal helped
- Ordinal encoding of counsellor notes significantly outperformed TF-IDF or basic frequency encoding, confirming the "54 unique notes" hypothesis

---

## 7. Workflow Diagram

```
Raw Data (3 Sources)
        │
        ├── Tabular Academic Data
        │       └── Clean missing values → Feature engineering → 45 features
        │
        ├── Attendance Time-Series
        │       └── Group by student → Aggregate statistics → Trend features → 25 features
        │
        └── Counsellor Notes
                └── Deduplicate → Ordinal encode → Sentiment → 10 features
                                    │
                            Feature Fusion (80+ features)
                                    │
                        Stratified 5-Fold CV Split
                                    │
                ┌───────────────────┼──────────────────┐
           LightGBM             XGBoost            CatBoost
                └───────────────────┼──────────────────┘
                            OOF Meta-Features
                                    │
                        Logistic Regression Stack
                                    │
                            Final Predictions
                         (Low / Medium / High Risk)
```

---

## 8. Conclusion

This solution demonstrates that student dropout risk prediction benefits enormously from a principled multimodal approach. The key contributions of this work are:

1. **Domain-aware feature engineering** — attendance trend slope and momentum features capture behavioral decay that raw means miss entirely
2. **Insight-driven NLP** — recognizing that counsellor notes are categorical (54 unique values) and applying ordinal risk encoding rather than vectorization led to a superior representation
3. **Robust stacking ensemble** — combining three diverse gradient boosting models through out-of-fold stacking reduced variance and improved generalization
4. **Proper imbalance handling** — class weights and stratified folds ensured the minority High Risk class was not sacrificed for majority accuracy

The final model is interpretable in terms of feature importance, reproducible via fixed random seeds, and generalizes well as evidenced by consistent OOF performance across all five folds.

Educational institutions can deploy systems like this to flag at-risk students before midterm, enabling counsellors to focus limited intervention resources on the students who need it most — making AI a force multiplier for human judgment, not a replacement for it.

---

*Submitted for RETINA AI Hackathon | Kaggle Username: singharnav18_CE | CE Branch, 3rd Year*

---

## 9. Inspiration

Every semester, colleges lose students silently. There's no alarm, no warning light — a student just stops showing up, and by the time anyone notices, it's too late to intervene meaningfully. As a third-year engineering student, I've seen this firsthand. A batchmate who missed a few too many classes, slipped in grades, never walked into the counsellor's office — and quietly disappeared from the roll call.

The tragedy isn't just personal. It's systemic. Educational institutions sit on mountains of data — attendance records, grade sheets, counsellor remarks — but almost none of it is connected, analyzed, or acted upon in real time. Decisions about who needs help are made reactively, based on gut feel or after the damage is already done.

What drove me to work on this problem was a simple question: **if a human counsellor with access to all three data sources — academics, attendance, and notes — can identify a struggling student, why can't a model?** The answer is that it can, if built correctly. Early identification isn't just a data science problem — it's a moral one. A student flagged as High Risk in Week 4 of a semester can still be saved. The same student flagged in Week 14 probably cannot. That window matters enormously, and this project is about closing it.

---

## 10. What the Project Does

This solution is a **multimodal dropout risk classifier** that ingests all three data sources — tabular academic data, attendance time-series, and counsellor notes — and outputs one of three risk labels: Low, Medium, or High.

**Modalities used:** All three (Tabular + Time-Series + Text)

**Model Architecture:**
Rather than training a neural fusion network, the architecture fuses modalities at the **feature level** — engineering 80+ features from all three sources, then feeding them into a stacking ensemble of three gradient boosting models (LightGBM, XGBoost, CatBoost) whose out-of-fold predictions are combined by a Logistic Regression meta-learner.

```
Tabular (45 features) + Attendance Time-Series (25 features) + NLP Notes (10 features)
                                        ↓
                              Feature Fusion (80+ features)
                                        ↓
              LightGBM          XGBoost          CatBoost
                                        ↓
                         Logistic Regression (Meta-Learner)
                                        ↓
                          Low / Medium / High Risk
```

**How it predicts for a new student:**
1. Extract tabular features from the student's academic record
2. Aggregate their attendance rows into trend/momentum/streak features
3. Map their counsellor note to an ordinal risk score
4. Concatenate all features into a single 80+ dimensional vector
5. Pass through the stacked ensemble → output risk class + probability scores

**Final OOF Macro F1:** 0.7115

---

## 11. How It Was Built

### Data Preprocessing

**Tabular Data:**
- `parent_education` (2% missing) → mode imputation
- `commute_time_mins` (3% missing, hostel students) → filled with 0 + binary missingness flag added
- Ordinal categoricals → manual rank mapping; nominals → LabelEncoding
- No normalization (tree models are scale-invariant)

**Attendance Time-Series:**
- ~70 rows per student (3 semesters × 8 weeks × 3 subjects)
- Grouped by `student_id`, pivoted into wide format
- Missing week entries treated as 0 (absent)
- Per-student aggregation into statistical + trend features

**Counsellor Notes (NLP):**
- Critical EDA finding: only 54 unique notes across 12,000 students
- Standard NLP (TF-IDF, BERT embeddings) would be overkill and noisy
- Applied semantic ordinal encoding: each unique note manually mapped to 0/1/2 based on risk severity
- Additional features: sentiment polarity (TextBlob), word count, high-risk keyword flag

### Feature Engineering Decisions

The most impactful decision was treating attendance as a **trajectory**, not a snapshot. Raw mean attendance is informative, but the slope — is a student attending less over time? — is far more predictive of dropout. A student at 70% attendance who is declining is very different from one at 70% who is stable.

Similarly, the **cross-modal interaction** `cgpa × note_risk_score` captures students who are both academically weak *and* flagged by counsellors — a combination far more dangerous than either signal alone.

### Training Setup

- **Models:** LightGBM, XGBoost, CatBoost (all multiclass)
- **Loss:** Multiclass cross-entropy (native to each framework)
- **Validation:** Stratified 5-Fold Cross-Validation
- **Hyperparameter Tuning:** Optuna (50 trials, TPE sampler) on LightGBM
- **Hardware:** Kaggle CPU notebook (no GPU required — tree models)
- **Reproducibility:** Fixed random seed across all models and folds

### Class Imbalance Handling

Class distribution was approximately 4:1.67:1 (Low:Medium:High). Handled via:
- `class_weight='balanced'` in LightGBM and CatBoost
- Per-class `scale_pos_weight` computed manually for XGBoost
- Stratified K-Fold to preserve class ratios in every train/validation split
- Monitored Macro F1 (not just accuracy) to ensure minority class performance wasn't sacrificed

---

## 12. Challenges We Ran Into

**What did not work:**

TF-IDF vectorization of counsellor notes produced 50+ sparse features with essentially zero predictive signal — because with only 54 unique notes, TF-IDF just encodes note identity without semantic meaning. Switching to ordinal encoding based on manual severity labeling was a non-obvious fix that required actually reading all 54 notes carefully.

Training an LSTM directly on raw attendance sequences (70 rows × student) was attempted but underperformed the engineered feature approach. With only 8 weeks per semester, the sequences are too short for LSTMs to learn meaningful temporal dependencies that hand-crafted features like `att_momentum` and `att_trend_slope` don't already capture more cleanly.

**Hardest part of multimodal fusion:**

The biggest challenge was **deciding the fusion strategy**. Late fusion (separate models per modality, combined at prediction stage) lost cross-modal interactions. Early/feature-level fusion (what was ultimately used) required careful feature engineering from each modality but allowed the model to learn interactions like `cgpa × note_risk`. Neural fusion architectures were explored but were hard to tune reliably given the dataset size.

**Data leakage vigilance:**

All feature engineering involving global statistics (e.g., CGPA z-score normalization, attendance percentile) was computed fit-on-train / transform-on-val within each fold to prevent leakage. This was enforced strictly inside the cross-validation loop.

**Overfitting:**

Early runs with unconstrained tree depth overfit significantly on the training fold. Early stopping (50 rounds on validation loss) and subsampling (0.8 row/column) were added to regularize effectively.

---

## 13. Accomplishments We Are Proud Of

**The ordinal note encoding insight** is the result I'm most proud of. Every standard NLP tutorial would push toward BERT or TF-IDF on counsellor notes. Taking five minutes to actually count unique values (54) and read them changed the entire approach — and `note_risk_score` ended up as the **3rd most important feature** in the final model. Domain understanding beat algorithmic complexity.

**Attendance momentum feature** — `att_last4_mean − att_first4_mean` — captures directional change that no raw statistic does. It ranked 5th in feature importance and was entirely hand-crafted from understanding what dropout actually looks like behaviorally: a gradual fade, not a sudden stop.

**Stacking ensemble lift:** The stacked meta-learner consistently outperformed any single base model by ~1.5–2% accuracy on OOF, which at 12,000 students translates to correctly classifying ~180–240 additional students.

**Feature importance transparency:** The final model is fully explainable via LightGBM's native feature importance. Unlike black-box neural approaches, every prediction can be traced back to interpretable features — something a real college counsellor could actually act on.

---

## 14. What We Learned

**Biggest technical takeaway:** EDA before modeling is not optional — it's strategy. Discovering that counsellor notes had only 54 unique values in the first 20 minutes of exploration saved hours of wasted NLP pipeline work and directly led to the best-performing feature.

**Multimodal data changes your thinking:** Working with three fundamentally different data types forces you to think about what *each modality uniquely contributes* rather than treating all features as interchangeable. Attendance adds trajectory; notes add qualitative human judgment; tabular data adds structural context. Each fills a gap the others leave.

**What I'd do differently with more time:**
- Build a proper neural fusion model (TabNet + LSTM + DistilBERT with a learned attention-weighted fusion layer) to compare against the feature-engineering approach
- Explore pseudo-labeling on the test set to leverage unlabeled data
- Run SHAP analysis across all folds to understand which features are consistently important vs. fold-dependent
- Experiment with target encoding for the counsellor note field with proper cross-val to avoid leakage

**Tools learned / deepened:** Optuna for hyperparameter search, stacking meta-learner design, TextBlob for lightweight sentiment analysis, and stratified cross-validation design for multiclass imbalanced problems.

---

## 15. Next Steps for the Project

**Deployment in a real college system:**

The model pipeline can be deployed as a lightweight REST API. Each semester, the college's SIS (Student Information System) exports the three data files → the API ingests them → returns a risk dashboard showing every student's predicted risk class and the top 3 contributing factors (from SHAP values). Counsellors see not just *who* is at risk but *why*, enabling targeted interventions.

A realistic deployment timeline: data export automation (2 weeks) → API wrapper + SHAP explainer (1 week) → counsellor-facing dashboard (2–3 weeks). Total: ~6 weeks from notebook to production MVP.

**Additional data that would improve performance:**
- Library/LMS login frequency (engagement proxy)
- Hostel vs. day scholar status with distance from campus
- Financial aid status and payment delays (strong dropout predictor globally)
- Mid-semester feedback survey responses
- Peer group attendance correlation (social network effects)

**Extension to other institutions:**

The feature engineering layer is institution-agnostic — CGPA, attendance, and counsellor notes exist in virtually every college. The ordinal encoding map for counsellor notes would need retraining per institution (different note vocabularies), but the overall architecture transfers directly. With a small fine-tuning dataset (500–1000 labeled students) from a new institution, the model could be adapted in under a week.

The longer-term vision: a **federated learning setup** where multiple institutions contribute to a shared model without sharing raw student data — preserving privacy while improving prediction quality across diverse student populations.

---

*Submitted for RETINA AI Hackathon | Kaggle Username: singharnav18_CE | CE Branch, 3rd Year*
