# Email Phishing Detection & Security Analysis (ML Pipeline & Streamlit Explorer)

An end-to-end machine learning project that classifies emails as **Phishing (`1`)** or **Legitimate (`0`)** using a dual-engine architecture: combining **TF-IDF N-Gram Text Semantics** with **19 Deterministic Lexical & Structural Threat Signals** (embedded IP links, HTML credential forms, urgency indicators, financial wire triggers, and header spoofing detection)—with a tuned **Decision Tree**, a **14-model benchmark**, full **EDA & cleaning**, and an interactive **Streamlit** web application.

---

## Key Highlights

- **Dual-Engine Feature Representation:** Combines sublinear TF-IDF unigram & bigram vocabulary representations (2,500 n-grams) with 19 handcrafted structural, lexical, and psychological indicators extracted deterministically from email headers and body text.
- **Zero-Network Threat Heuristics:** Evaluates raw IP address URLs (`http://192.168.x.x`), high-risk TLDs (`.xyz`, `.top`, `.tk`), embedded HTML forms (`<form>`, `<input>`), capital letter urgency ratios, and free webmail spoofing patterns in milliseconds without visiting external links.
- **Leakage-Free Preprocessing:** Audited raw datasets (`CEAS_08.csv` 39,154 rows), eliminated duplicate text messages *prior* to stratified 80/20 train/test splitting, verified class balance, and strictly encapsulated scaling and transformation inside validation pipelines.
- **Tuned Decision Tree + 14-Model Comparison:** Tuned a `DecisionTreeClassifier` via 5-fold `GridSearchCV` with cost-complexity pruning (`ccp_alpha`) on the structural feature space for complete white-box explainability, and benchmarked against 13 other classifiers across linear, probabilistic, distance, kernel, neural, bagging, and gradient-boosting families (Logistic Regression, LightGBM, Random Forest, XGBoost, HistGradientBoosting, MLP Neural Network, etc.).
- **Interactive Streamlit Web App (`app.py`):** UI featuring single email security inspection with confidence gauges, triggered threat reason explanations, live feature inspection tables, batch email verification, and full model comparison dashboards.

---

## Repository Structure

```text
emaildetection/
├── app.py                              # Interactive Streamlit web application
├── dataset/
│   └── email_dataset.csv               # Cleaned & balanced email dataset (12,000 samples)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                # Dataset loading, auditing, deduplication, stratified split
│   ├── feature_extractor.py            # 19 structural/lexical features + Hybrid TF-IDF vectorizer
│   └── train.py                        # Full training, tuning, CV, bootstrap CI & report script
├── models/
│   ├── best_model.joblib               # Top-performing cross-validation model
│   ├── random_forest.joblib            # Production Random Forest ensemble
│   ├── decision_tree_tuned.joblib      # Tuned & pruned Decision Tree classifier
│   ├── vectorizer.joblib               # Fitted HybridEmailVectorizer
│   └── model_suite.joblib              # Multi-model inference bundle
├── reports/
│   ├── model_comparison.csv            # 14-model CV + holdout metrics table
│   ├── pipeline_report.json            # Structured audit, parameters, CIs & artifact sizes
│   ├── decision_tree_rules.txt         # Exported human-readable Decision Tree rules
│   ├── holdout_predictions.csv         # Holdout test set predictions & probabilities
│   └── figures/                        # Generated EDA, ROC/PR, CM & Feature Importance PNGs
│       ├── eda_class_distribution.png
│       ├── eda_feature_correlations.png
│       ├── eda_text_length_distributions.png
│       ├── decision_tree_pruning.png
│       ├── decision_tree_structure.png
│       ├── model_comparison.png
│       ├── confusion_matrices.png
│       ├── roc_pr_curves.png
│       └── feature_importance.png
├── tests/
│   ├── test_feature_extractor.py       # Unit tests for email feature extraction & risk signals
│   └── test_pipeline.py                # Integration tests for data pipeline & split integrity
├── requirements.txt
└── README.md
```

---

## Feature Engineering Breakdown (19 Structural & Linguistic Features)

| Feature | Type | Description |
| :--- | :---: | :--- |
| `SubjectLength` | Integer | Total character length of the email subject line |
| `BodyWordCount` | Integer | Word count in the email body (collinearity-pruned) |
| `SubjectCapsRatio` | Float | Ratio of uppercase letters in subject (urgency indicator) |
| `BodyCapsRatio` | Float | Ratio of uppercase letters in email body |
| `ExclamationCount` | Integer | Total frequency of exclamation marks `!` |
| `QuestionCount` | Integer | Total frequency of question marks `?` |
| `DollarCount` | Integer | Total frequency of currency symbols `$` |
| `UrgencyWordCount` | Integer | Matches for urgency triggers (`urgent`, `suspended`, `immediate`, `terminate`, `locked`) |
| `FinancialWordCount` | Integer | Matches for monetary triggers (`bank`, `wire`, `transfer`, `prize`, `invoice`, `million`) |
| `CredentialWordCount` | Integer | Matches for credential targets (`password`, `login`, `verify`, `credentials`, `security update`) |
| `UrlCount` | Integer | Total count of URLs embedded in subject and body |
| `HasUrl` | Binary | Flag indicating presence of one or more clickable links |
| `HasIpUrl` | Binary | Flag if any embedded URL points directly to a raw IPv4/IPv6 address |
| `HtmlTagCount` | Integer | Total count of HTML tags in email content |
| `SuspiciousTldCount` | Integer | Count of links hosted on suspicious top-level domains (`.xyz`, `.top`, `.tk`, `.cc`) |
| `SenderIsFreeMail` | Binary | Flag if sender uses public free webmail (`gmail.com`, `yahoo.com`, `hotmail.com`) |

---

## Optimized Model Benchmark Leaderboard (5-Fold CV & Held-Out Test, n = 2,400)

| Model | 5-Fold CV Acc | Holdout Acc | 95% Bootstrap CI | Precision | Recall | F1-Score | ROC-AUC | Inf Latency (ms/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (Linear Calibrated)** | 0.9894 | **0.9938** | [0.9908, 0.9967] | 0.9925 | **0.9950** | **0.9938** | 0.9990 | 6.85 ms |
| **MLP Neural Net** | 0.9901 | 0.9933 | [0.9900, 0.9963] | 0.9925 | 0.9942 | 0.9933 | 0.9992 | 4.86 ms |
| **LightGBM** *(CV Best)* | **0.9905** | 0.9921 | [0.9883, 0.9954] | 0.9900 | 0.9942 | 0.9921 | **0.9993** | 16.16 ms |
| **Random Forest** | 0.9883 | 0.9896 | [0.9854, 0.9933] | 0.9892 | 0.9900 | 0.9896 | 0.9993 | 123.46 ms |
| **XGBoost** | 0.9872 | 0.9883 | [0.9838, 0.9925] | 0.9851 | 0.9917 | 0.9884 | 0.9991 | 6.10 ms |
| **Logistic Regression** | 0.9826 | 0.9867 | [0.9821, 0.9913] | 0.9842 | 0.9892 | 0.9867 | 0.9986 | **1.15 ms** |
| **Decision Tree (Tuned)** | 0.9760 | **0.9729** | [0.9658, 0.9792] | 0.9765 | 0.9692 | **0.9728** | **0.9793** | **1.62 ms** |

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Reproduce training, EDA, and model artifacts
```bash
python src/train.py
```

### 3. Run unit & integration tests
```bash
pytest -v
```

### 4. Launch the Streamlit web application
```bash
streamlit run app.py
```
