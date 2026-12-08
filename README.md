# Predicting Stroke Risk from Patient Health Records

**CS-13410 Introduction to Machine Learning · Fall 2026 · BSCS**
Department of Computer Science & IT, Faculty of Information Technology, The University of Lahore

Semester project, Parts 1 to 5: one real-world dataset taken through the complete machine learning lifecycle, from problem framing and a leakage-free preprocessing pipeline to ensembles, a neural network, unsupervised analysis, interpretability, fairness and a deployment plan.

| Group Member | Student ID |
| --- | --- |
| Faiza Saleem Mian | 70149372 |
| Khadija Shakeel | 70149379 |
| Manahil Shahzad | 70150284 |

---

## The problem

Stroke is one of the leading causes of death and disability worldwide. The question behind this project is whether routine patient information (age, hypertension, heart disease, glucose level, BMI, lifestyle) can be used to flag the patients at the highest risk, so that screening and preventive care reach them first.

| Item | Decision |
| --- | --- |
| Target | `stroke` (1 = had a stroke, 0 = no stroke) |
| Task | Supervised binary classification |
| Positive class | Stroke, because missing an at-risk patient is the costly mistake |
| Metrics | ROC-AUC, PR-AUC (average precision), recall and F1 of the stroke class. Accuracy is not used to judge models, because only 4.9 % of patients had a stroke and predicting "no stroke" for everyone already scores about 95 %. |
| Evaluation | Stratified 80/20 train/test split made before any preprocessing is fitted; 5-fold stratified cross-validation on the training set for every comparison and every tuning step; the test set is opened only after the model has been selected. |

## Dataset

**Stroke Prediction Dataset** by fedesoriano, published on Kaggle:
https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

- 5,110 patients, 12 columns (`id`, `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`, `stroke`)
- 249 strokes (4.9 %), so the classes are severely imbalanced
- 201 missing BMI values (3.9 %), 1,544 "Unknown" smoking entries (30 %), one patient with gender "Other", outliers in glucose and BMI
- The Kaggle page lists the source as confidential, restricts use to educational purposes and asks users to credit the author. This project is for learning only, and the dataset is credited to fedesoriano throughout.

A copy of the Kaggle file is included in `data/` so the notebook runs offline. If it is missing, the notebook downloads it from Kaggle with `kagglehub`, and if that fails it uses a public copy of the same file. An integrity check (5,110 rows, 249 strokes, 201 missing BMI values) runs before anything else.

## Results at a glance

All numbers come from the executed final notebook. Cross-validation (CV) uses the same 5 training folds for every model; the test set has 1,022 patients, of whom 50 had a stroke.

| Part | Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
| --- | --- | --- | --- | --- | --- |
| 1 | Logistic regression (class-weighted, pipeline check) | 0.853 | 0.231 | 0.841 | 0.239 |
| 2 | Gaussian Naive Bayes | 0.839 | 0.198 | 0.815 | 0.173 |
| 2 | Decision tree (depth 6, balanced) | 0.802 | 0.159 | 0.782 | 0.168 |
| 3 | Ridge logistic regression (grid search) | 0.854 | 0.228 | 0.841 | 0.241 |
| 3 | Random Forest (random search) | 0.852 | 0.218 | 0.840 | 0.255 |
| 3 | AdaBoost (random search) | 0.854 | 0.228 | 0.840 | 0.241 |
| 3 | **XGBoost (Optuna), selected model** | **0.857** | **0.253** | **0.843** | **0.250** |
| 3 | LightGBM (Optuna) | 0.857 | 0.233 | 0.839 | 0.243 |
| 4 | Keras MLP (dropout + L2 + early stopping, random search) | 0.850 | 0.250 | 0.840 | 0.228 |

A random model has a PR-AUC equal to the stroke rate, 0.049.

**Selected model.** Tuned XGBoost, chosen by a rule fixed in advance (highest CV ROC-AUC, ties broken by PR-AUC) before the test set was opened. Its 95 % bootstrap interval for test ROC-AUC is 0.786 to 0.897.

**Operating points on the test set** (thresholds chosen on out-of-fold training predictions only):

| Operating point | Threshold | Recall | Precision | F1 | Patients flagged | Strokes found |
| --- | --- | --- | --- | --- | --- | --- |
| A: maximum F1 | 0.234 | 0.58 | 0.25 | 0.349 | 11.4 % | 29 of 50 |
| B: recall ≥ 0.80 | 0.128 | 0.80 | 0.14 | 0.242 | 27.4 % | 40 of 50 |

**What the project found**

- Every strong model sits within noise of the others (test ROC-AUC 0.839 to 0.843), and the simple logistic regression from Part 1 is in that group.
- Age dominates. Age on its own, used directly as a risk score, gives a test ROC-AUC of 0.834, so the models add about 0.01 on top of it. Permutation importance and SHAP agree.
- The decision threshold matters far more than the model choice. At the default 0.5 cut-off the tuned ensembles find no strokes at all.
- k-means (k = 3, chosen by silhouette) finds stable patient segments with stroke rates of 0.2 %, 5.0 % and 13.2 % without ever seeing the label.
- The model's errors fall very unevenly across age groups: about half of healthy patients aged 65 and over are flagged, while strokes under 65 are mostly missed.
- The `bmi_missing` indicator helped in cross-validation but did not hold up on the test set, and the raw scores over-predict risk until they are recalibrated (Part 5).

## Repository structure

```
.
├── ML_Project_Part5_Final_Integrated.ipynb   Final notebook: Parts 1-4 consolidated + Part 5 (executed, with outputs)
├── README.md
├── requirements.txt                          Pinned library versions of the recorded run
├── data/
│   └── healthcare-dataset-stroke-data.csv    Kaggle Stroke Prediction Dataset (fedesoriano)
├── models/
│   └── final_xgboost_pipeline.joblib         Fitted final pipeline (preprocessing + tuned XGBoost) + thresholds
├── src/
│   ├── stroke_components.py                  OutlierCapper and add_features, needed to load the saved model
│   └── predict.py                            Command-line scoring script (deployment example)
├── parts/                                    The four individual part notebooks as originally submitted
│   ├── ML_Project_Part1.ipynb
│   ├── ML_Project_Part2.ipynb
│   ├── ML_Project_Part3.ipynb
│   └── ML_Project_Part4.ipynb
└── report/
    ├── Final_Report_Stroke_Risk_Prediction.pdf
    └── Final_Report_Stroke_Risk_Prediction.docx
```

## How to run

**Locally**

```bash
git clone <your-repository-url>
cd <repository-folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ML_Project_Part5_Final_Integrated.ipynb
```

Then choose *Run All*. A full run takes roughly 30 minutes on one CPU core. Most of that time goes to the Part 3 grid search over regularised logistic regression and the Part 4 neural-network search.

**Google Colab**

Upload the notebook, then either upload `healthcare-dataset-stroke-data.csv` next to it or set `USE_UPLOAD = True` in the data-loading cell. If neither is done, the notebook downloads the file automatically. Optuna and SHAP are installed automatically if Colab does not have them.

## What each part covers

| Part | Brief requirement | Where in the final notebook |
| --- | --- | --- |
| **1** Data preparation (CLO-2) | Problem framing; missing values, outliers, imbalance; scaling, encoding, feature construction and selection; `Pipeline` / `ColumnTransformer` with no leakage; EDA with 3+ visualisations | Part 1, Sections 1 to 10 (seven EDA sections, three explicit leakage checks) |
| **2** Supervised baseline (CLO-3) | Naive Bayes vs decision tree; one information-gain split by hand; cross-validated metrics; comparison | Part 2, Sections 4 to 9 (information gain of `is_senior` = 0.167 on a 30-patient worked case) |
| **3** Ensembles and tuning (CLO-3) | Random Forest, AdaBoost, XGBoost / LightGBM; Ridge, Lasso, Elastic Net; grid, random and Optuna search; held-out test results | Part 3, Sections 3 to 11 |
| **4** Neural network and unsupervised (CLO-4) | Keras MLP with dropout, weight decay and early stopping; PCA and k-means; comparison with Part 3; interpretability and fairness | Part 4, Sections 3 to 10 |
| **5** Final integration (CLO-2, 3, 4) | One consolidated notebook; GitHub repository; report; deployment / monitoring note; responsible-use statement | Part 5, Sections 1 to 8, this repository and `report/` |

Section numbers inside each part are the same as in the individual part submissions, so "Part 3, Section 9.3" means the same analysis in both.

## Method in brief

**Preprocessing (Part 1).** All steps live inside one scikit-learn `Pipeline`, so they are re-fitted on the training part of every cross-validation fold:

1. Feature construction (stateless): `ever_married_yes`, `urban_residence`, `bmi_missing`, `is_senior` (age ≥ 65), `comorbidity_count`
2. Median imputation for numeric features, most-frequent imputation for binary and categorical features
3. Outlier capping at 3 × IQR with fences learned from training data (`OutlierCapper`, a custom transformer), which keeps clinically meaningful high glucose values
4. `StandardScaler` for numeric features, one-hot encoding for `gender`, `work_type` and `smoking_status`
5. `SelectKBest` (ANOVA F-test, k = 18 of 22 encoded features)

Class imbalance is handled with stratified splitting and folds, class weights, and imbalance-aware metrics rather than oversampling.

**Models.** Logistic regression (Part 1 reference); Gaussian Naive Bayes and a decision tree (Part 2); Random Forest, AdaBoost, XGBoost, LightGBM and Ridge / Lasso / Elastic Net logistic regression, tuned with grid search, random search and Optuna (Part 3); a Keras MLP wrapped as a scikit-learn estimator so it uses the same pipeline and folds (Part 4).

**Analysis.** Paired bootstrap comparison of XGBoost and the MLP, decision thresholds chosen from out-of-fold training predictions, calibration (reliability curve and Brier score), PCA and k-means with silhouette, bootstrap stability and test-set generalisation checks, permutation importance and SHAP, and subgroup error rates by gender, residence and age band with bootstrap intervals.

## Using the saved model

```bash
python src/predict.py --input data/healthcare-dataset-stroke-data.csv --head 5
python src/predict.py --input new_patients.csv --operating-point recall80 --output scored.csv
```

The input must contain the raw Kaggle columns. The script prints a risk score and a screening flag for each patient. The scores are for ranking patients, not calibrated probabilities, and the tool is for education only.

## Deployment, monitoring and responsible use

Part 5 of the notebook contains the full deployment and monitoring note and the responsible-use statement. In short:

- The model would run as one saved pipeline behind an internal endpoint or batch job, with input validation, a documented and versioned threshold, and a clinician reviewing every flag.
- Monitoring covers input drift (including the share of missing BMI), output drift (share of patients flagged) and quarterly performance on confirmed outcomes, overall and per subgroup, with a fixed retraining and re-validation policy.
- The model is a screening and prioritisation aid at most, never a diagnostic tool. Before any real use it would need external validation on documented patient data, recalibration, retraining without `bmi_missing`, and a deliberate decision about the age trade-off.

## Notes on the integration (Parts 1 to 4 into one notebook)

- Setup, data loading, the pipeline definition and the train/test split are defined once at the top instead of being repeated in every part. Nothing in the analysis was changed.
- The individual Part 1 file also set pandas output on the `ColumnTransformer`, while Parts 2 to 4 did not. The shared definition follows Parts 2 to 4. This affects only the output container, not any number.
- In the standalone Part 4 notebook the Part 3 XGBoost was re-created by repeating the same Optuna study. Here the Part 3 study is still in memory, so its best parameters are reused directly (same CV ROC-AUC, 0.8574).
- The individual Part 2 notebook was submitted without saved outputs, and its results table was written from a representative run. Running it here confirms every value except the decision tree PR-AUC, which is 0.159 ± 0.020 rather than the 0.162 ± 0.017 written in Part 2. The final notebook shows the executed value and notes the correction.
- Every other output in the final notebook was compared with the outputs saved in the Part 1, 3 and 4 notebooks: all 54 code cells with recorded outputs reproduce them exactly.

## Reproducibility

- Seeds: `random_state = 42` everywhere, Optuna `TPESampler(seed=42)`, Keras seed 42 (two fits with the same seed give identical predictions, Part 4, Section 4.1).
- Recorded run: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, Optuna 5.1.0, Keras 3.15.1 with TensorFlow 2.22, SHAP 0.54.1, pandas 3.0.5, NumPy 2.5.3. Other versions may give small numerical differences.

## Report

The final written report (introduction, dataset and preprocessing, methods, results, discussion, conclusion, references) is in `report/`.

## Acknowledgements

Dataset: fedesoriano, *Stroke Prediction Dataset*, Kaggle, https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset. Used for educational purposes, as its terms require.
