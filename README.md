# MediCare AI — Healthcare Analytics & Diabetes Risk Estimation

Educational portfolio project that demonstrates data preprocessing, EDA, binary classification, a Streamlit dashboard, SQL schema/queries, and a small TF-IDF-based document retrieval demo.

> **Important health limitation:** This is an educational model using a small historical dataset. It is not clinically validated, is not a medical device, and must not be used for diagnosis, treatment, or medical decisions.

## Project modules

- **Data:** Pima Indians Diabetes dataset (768 rows, 8 predictors + target)
- **Data prep / model:** pandas, scikit-learn pipeline (median imputation, scaling, Logistic Regression and Random Forest comparison)
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- **App:** Streamlit with overview charts, estimator demo, and TF-IDF reference-note retrieval
- **SQL:** MySQL schema and example queries; optional CSV-to-MySQL loader

## Dataset

This project downloads the dataset when you run the downloader:

- CSV mirror: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
- Dataset page: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

The dataset is historical and limited (Pima women, age 21+). Its limitations should be discussed in your README/interview. The app score is **not** a clinically calibrated personal risk.

## Setup on Windows

### 1. Install
Install Python 3.11, VS Code, and (optional for SQL stage) MySQL Community Server + Workbench.

### 2. Open the folder in VS Code
Extract the ZIP, open the `medicare_ai_project` folder in VS Code.

### 3. Create a virtual environment (VS Code terminal / PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, use Command Prompt:
```cmd
.venv\Scripts\activate.bat
```

### 4. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download dataset
```bash
python src/download_data.py
```
This writes `data/diabetes.csv` with column headers.

### 6. Train models and save evaluation
```bash
python src/train_model.py
```
This compares Logistic Regression and Random Forest on a stratified 80/20 train/test split, chooses the model with the higher test F1-score, and saves:
- `models/diabetes_pipeline.joblib`
- `reports/metrics.json`

Use these metrics for your resume only after inspecting them. The test set is used for model selection in this simple demo; for a more rigorous report, use cross-validation for selection and a final untouched test set.

### 7. Run the Streamlit app
```bash
streamlit run app.py
```
The browser opens the app. It has three tabs:
1. Dataset analytics
2. Educational diabetes model estimator
3. TF-IDF retrieval from the bundled educational health notes

The third tab is **retrieval-only**; it does not call an LLM and should not be described as a generative AI chatbot. It demonstrates document retrieval and source-note search. To make it true generative RAG, later add a language model and grounded generation.

## MySQL stage (optional)

1. Open MySQL Workbench and run `sql/schema.sql`.
2. Edit `DB_CONFIG` in `src/etl_to_mysql.py` with your MySQL password.
3. Ensure the CSV exists (download it in step 5).
4. Run:
```bash
python src/etl_to_mysql.py
```
5. Try the sample queries in `sql/schema.sql`.

Do not place real patient-identifiable data into this demo.

## Folder structure

```text
medicare_ai_project/
├── app.py
├── requirements.txt
├── data/
│   └── (downloaded CSV goes here)
├── src/
│   ├── download_data.py
│   ├── train_model.py
│   └── etl_to_mysql.py
├── sql/
│   └── schema.sql
├── knowledge/
│   └── health_information.txt
├── models/
│   └── (trained model is generated here)
└── reports/
    └── (metrics.json is generated here)
```

## Interview talking points

- Why this is supervised binary classification
- Data quality: zeros in some medical measurement columns can represent missing/unrecorded values in this dataset; verify and treat carefully
- Why a pipeline is used to prevent preprocessing mismatch
- Why class imbalance can make accuracy misleading
- Precision vs recall trade-off
- Why this dataset is not representative of all populations and cannot be used clinically
- The current assistant is retrieval-based, not LLM-generated

## Resume note

Do not claim technologies or components that you did not personally run and understand. Mention actual metrics from `reports/metrics.json` only after the script runs successfully.
