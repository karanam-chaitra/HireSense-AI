# HireSense AI – ML-Based Resume–Job Matching

## Abstract

HireSense AI is a local academic decision-support prototype. It parses PDF and DOCX resumes, extracts skills from a configurable dictionary, calculates matching features, and compares five supervised classifiers. Its generated training labels come from an explicit synthetic suitability rubric. They do not represent real hiring outcomes, and reported test metrics are measurements against that simulated rubric only.

## Problem, objective, and systems

Manual resume review takes time and can be inconsistent. This prototype organizes available resume evidence against eight job roles and lets a recruiter compare candidates. A basic existing workflow relies on manual reading or keyword matching; the proposed workflow adds repeatable feature calculation, held-out evaluation, and a learned three-class prediction. The classifier is a decision-support aid, not an automatic hiring authority.

## Architecture

```mermaid
flowchart LR
  A[PDF / DOCX resume] --> B[Parser]
  B --> C[Skill and experience evidence]
  D[Job profile] --> E[Feature engineering]
  C --> E
  E --> F[Trained classifier]
  F --> G[Streamlit review and comparison]
  H[Synthetic labeled examples] --> I[Train and evaluate five models]
  I --> F
```

ML workflow: synthetic candidates/jobs → rubric labels → stratified train/test split → training-only cross-validation → five classifiers → test metrics → Macro-F1 selection → joblib artifacts.

## Technologies and data

Python, pandas, NumPy, scikit-learn, TF-IDF, cosine similarity, regex, pypdf, python-docx, Streamlit, Matplotlib, joblib, pytest.

`data/candidates.csv` contains 120 generated profiles; `data/jobs.csv` contains eight roles; `data/training_dataset.csv` contains 960 candidate-role pairs. The generated labels use a weighted combination of required-skill coverage (48%), simulated text similarity (18%), minimum-experience match (22%), preferred-experience match (12%), plus bounded noise. Thresholds are 0.67 for Suitable and 0.39 for Moderately Suitable. This is a documented simulated judgment policy, not ground truth. Candidate names are display-only and never enter model features. The split is stratified; feature values are already prepared by a transparent formula and no test labels are used during fitting.

### Data dictionary

| File/field | Meaning |
|---|---|
| candidates.csv: Candidate_ID, Candidate_Name | Synthetic identifier and display-only synthetic name |
| Education, Total_Experience_Months | Synthetic profile attributes |
| Resume_Text, Skills | Generated resume-like text and detected skill list |
| jobs.csv: Job_Title, Job_Description | One of eight role profiles |
| Required_Skills | Semicolon-separated role requirements |
| training_dataset.csv: matching fields | Seven numeric model features |
| Suitability_Label | Synthetic target: Suitable, Moderately Suitable, Not Suitable |

## Feature and model methodology

TF-IDF weights terms by their usefulness in a document and downweights common terms. Cosine similarity compares the resulting resume and job vectors by orientation. Classification is used because the output is one of three discrete suitability bands. Numeric matching features include text similarity, skill coverage, minimum/preferred experience scores, missing/required skill counts, and relevant months.

The five evaluated classifiers are Logistic Regression (linear probabilistic baseline), Decision Tree (interpretable rule splits), Random Forest (bagged trees), Support Vector Machine (margin-based boundary), and Gradient Boosting (sequential error-correcting trees). A stratified 78/22 holdout is shared by all. Five-fold training CV provides supporting Macro-F1 evidence. The selected model is the highest actual held-out Macro-F1; training and test Macro-F1 are both reported to help inspect overfit.

Matching score is a separate transparent weighted score (45% skill, 20% text similarity, 25% minimum experience, 10% preferred experience). The classifier output is a predicted class. Class probabilities are model score estimates for these synthetic classes; they are not a candidate's hiring probability.

Total experience is a candidate-wide duration. Skill-wise experience is recorded only where a skill has explicit duration evidence or candidate-confirmed months; the system does not distribute total experience across all skills. It does not yet infer employment date intervals or merge overlapping records automatically.

## Installation and running (Windows)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.train_model
python -m streamlit run website/app.py
```

Or launch `run_app.bat` after training. Run checks with `python -m pytest tests -v`. Paths are resolved relative to this project, so commands should run from its root.

## Website

The Streamlit sidebar provides Home, Resume Analysis, ML Prediction, Model Performance, and Candidate Comparison. Resume analysis supports PDF/DOCX and displays extracted contact fields, skills/categories, work section, skill experience evidence, matches, and gaps. Performance charts and report load saved evaluation artifacts. Candidate comparison ranks selected synthetic candidates for a selected role. A trained model is required; prediction raises a clear message if model artifacts are absent.

## Results and limitations

See `results/model_comparison.csv`, `results/model_metrics.json`, `results/classification_report.txt`, and `results/confusion_matrix.png` for metrics from the actual run. No performance claim is transferable to real hiring. PDF extraction may not read scanned images; OCR is not included. Skill dictionaries are finite. Experience parsing is conservative and cannot validate claims. Streamlit upload state is local to the running app. Fairness, privacy, and legal suitability require substantial review before any real recruitment use.

## Viva questions and answers

1. **Why TF-IDF?** It represents text using term importance without external services.
2. **Why cosine similarity?** It compares document vector direction and is insensitive to document length scale.
3. **Why classification?** Suitability is represented as one of three discrete classes.
4. **How do the classifiers differ?** Linear boundary, single tree, bagged trees, maximum-margin boundary, and sequential boosting respectively.
5. **How is the best selected?** Highest held-out Macro-F1, with five-fold training CV as supporting evidence.
6. **Matching score vs probability?** The matching score is a defined weighted formula; class probability is the model's estimate for a synthetic class.
7. **Total vs skill-wise experience?** Total months cover all work; skill-wise months require skill-specific evidence and are not copied from total.

## Project report

The sections above form the project report: abstract, introduction/problem, objectives, baseline/proposed systems, architecture, dataset, preprocessing/features, algorithms, evaluation procedure, interface, limitations, and future enhancements. Future work includes OCR, structured date-range experience with overlap resolution, human-confirmed evidence records, broader validated data, bias audits, model calibration, and secure deployment.
