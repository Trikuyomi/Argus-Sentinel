<p align="center">
  <img src="docs/screenshot/ARGUS%20Sentinel_%20AI%20Fraud%20Detection%20banner.png" alt="ARGUS - AI Fraud Detection Banner" width="100%" />
</p>

\# ARGUS

\### Intelligent Financial Fraud Detection \& Risk Intelligence System



\*\*Every Transaction Watched. Every Threat Investigated.\*\*



ARGUS is a machine-learning-powered bank transaction fraud detection and risk intelligence system. It combines supervised fraud classification, unsupervised anomaly detection, behavioural feature engineering, risk scoring, and Explainable AI to identify potentially fraudulent financial transactions.



The system integrates an XGBoost fraud detection model and an Isolation Forest anomaly detection model into a FastAPI backend, with MySQL persistence and an interactive Streamlit dashboard.



\---



\## 1. Project Overview



Financial fraud detection is challenging because fraudulent transactions represent a small proportion of overall transaction activity. A model that simply predicts every transaction as legitimate can achieve deceptively high accuracy while failing to identify actual fraud.



ARGUS addresses this problem through a combined detection architecture:



\- \*\*Supervised detection:\*\* XGBoost identifies transactions exhibiting patterns associated with known fraud.

\- \*\*Unsupervised detection:\*\* Isolation Forest identifies unusual transaction behaviour independently of the supervised classification.

\- \*\*Behavioural intelligence:\*\* Historical transaction features provide customer and merchant context.

\- \*\*Risk intelligence:\*\* Fraud probability and anomaly scores are combined into interpretable risk information.

\- \*\*Explainability:\*\* SHAP explains the factors influencing individual predictions.

\- \*\*API and persistence:\*\* FastAPI handles predictions, while MySQL stores transactions and prediction results.

\- \*\*Interactive dashboard:\*\* Streamlit provides a user-facing interface.

##2. 📸 Application Screenshots

ARGUS provides an interactive fraud detection dashboard, real-time transaction risk assessment, and transaction-level investigation capabilities.

### 1. Main Dashboard

The central dashboard presents an overview of fraud activity, transaction patterns, and financial risk indicators.

![ARGUS Main Dashboard](docs/screenshot/main-dashboard.png)

### 2. Critical Transaction Detection

Demonstrates transaction-level fraud assessment, including fraud probability, anomaly score, and risk classification.

![ARGUS Critical Transaction Detection](docs/screenshot/critical-transaction.png)

### 3. Live Transaction Prediction

Shows the live prediction workflow and model-generated risk assessment for an individual transaction.

![ARGUS Live Transaction Prediction](docs/screenshot/live-prediction.png)

### 4. Transaction Analysis

Displays transaction-level analysis to support fraud investigation and risk monitoring.

![ARGUS Transaction Analysis](docs/screenshot/transaction-analysis.png)

\## 3. System Architecture



```mermaid

flowchart TD

&#x20;   A\["BankSim Transaction Dataset"] --> B\["Data Cleaning \& Processing"]

&#x20;   B --> C\["Behavioural Feature Engineering"]

&#x20;   C --> D\["Chronological Data Splitting"]



&#x20;   D --> E\["XGBoost Fraud Classifier"]

&#x20;   D --> F\["Isolation Forest Anomaly Detector"]



&#x20;   E --> G\["Fraud Probability"]

&#x20;   F --> H\["Anomaly Score"]



&#x20;   G --> I\["Risk Scoring \& SHAP Explainability"]

&#x20;   H --> I



&#x20;   I --> J\["FastAPI Backend"]

&#x20;   J --> K\[("MySQL Database")]

&#x20;   J --> L\["Streamlit Dashboard"]



&#x20;   L --> M\["Prediction Results \& Risk Intelligence"]

```



\### Application architecture



| Layer | Technology | Responsibility |

|---|---|---|

| Data processing | Pandas, NumPy | Cleaning and transformation |

| Feature engineering | Python, Pandas | Historical and behavioural features |

| Fraud classification | XGBoost | Supervised fraud prediction |

| Anomaly detection | Isolation Forest | Unusual transaction identification |

| Explainability | SHAP | Model prediction explanations |

| Backend | FastAPI | Prediction and validation endpoints |

| Database | MySQL, SQLAlchemy | Transaction and prediction persistence |

| Frontend | Streamlit | Interactive dashboard |

| Model persistence | Joblib | Loading trained model artifacts |



\## 3. Dataset and Data Processing



ARGUS uses the \*\*BankSim synthetic banking transaction dataset\*\*.



Dataset source: \[BankSim on Kaggle](https://www.kaggle.com/datasets/ntnu-testimon/banksim1)



The dataset contains simulated banking transactions, including transaction amounts, customer identifiers, merchant identifiers, transaction categories, and fraud labels.



\### Data processing workflow



1\. Data inspection and profiling.

2\. Duplicate and invalid-record analysis.

3\. Data cleaning and transformation.

4\. Exploratory data analysis.

5\. Behavioural and historical feature engineering.

6\. Chronological train, validation, and test splitting.

7\. Model training and evaluation.



\### Chronological data splitting



ARGUS uses a chronological 70/15/15 split rather than a random split.



| Dataset | Transaction steps | Records | Fraud records | Fraud rate |

|---|---:|---:|---:|---:|

| Training | 0–124 | 392,733 | 5,000 | 1.2731% |

| Validation | 125–152 | 101,793 | 1,120 | 1.1003% |

| Testing | 153–179 | 100,117 | 1,080 | 1.0787% |



The validation set is used for model selection and threshold refinement. The final test set is kept separate for final performance evaluation.



\*\*Historical feature integrity:\*\* Historical features use transactions from strictly earlier steps (`step < current\_step`). Same-step and future transactions are excluded to prevent temporal leakage.



BankSim uses discrete time steps rather than individual transaction timestamps, so transactions within the same step cannot be reliably ordered.



\## 4. Machine Learning Models



\### 4.1 Supervised Fraud Detection — XGBoost



XGBoost is the primary fraud classification model.



It estimates the probability that a transaction belongs to the fraudulent class.



The project explored multiple supervised approaches, including:



\- Logistic Regression

\- Random Forest

\- XGBoost



The final selected inference model is the default XGBoost model.



\*\*Validation-selected classification threshold: 0.456\*\*



A transaction is classified as fraudulent when its predicted probability reaches or exceeds the selected threshold.



\### 4.2 Unsupervised Anomaly Detection — Isolation Forest



Isolation Forest identifies unusual transactions based on their behavioural characteristics.



Unlike the supervised classifier, it does not require fraud labels to learn normal transaction patterns.



Its role is to provide an independent investigation signal that can identify suspicious transactions even when the supervised model does not classify them as fraud.



\*\*Validation anomaly threshold: 0.571824\*\*



The anomaly detector acts as a secondary detection mechanism, not a replacement for the primary classifier.



\### 4.3 Risk Scoring



ARGUS translates the fraud probability into four project-specific risk bands.



| Risk level | Fraud probability |

|---|---:|

| Low | 0 to less than 0.01 |

| Medium | 0.01 to less than 0.10 |

| High | 0.10 to less than 0.456 |

| Critical | 0.456 to 1.00 |



Anomaly detection is reported separately from the supervised fraud classification.



Consequently, a transaction may receive a High risk band while not being classified as fraud, or may be anomaly-flagged independently.



These risk bands are project-specific operating thresholds, not banking-industry standards or calibrated real-world risk probabilities.



\## 5. Model Performance



\### 5.1 Final XGBoost Test Results



The following results were obtained on the untouched chronological test set.



<details>

<summary><strong>Final test metrics</strong></summary>



| Metric | Result |

|---|---:|

| Accuracy | 99.72% |

| Precision | 90.37% |

| Recall | 82.50% |

| F1-score | 86.25% |

| Specificity | 99.90% |

| PR-AUC | 0.9353 |

| ROC-AUC | 0.9988 |

| False Positive Rate | 0.0959% |



</details>



\### 5.2 Confusion Matrix



| | Predicted legitimate | Predicted fraud |

|---|---:|---:|

| Actual legitimate | 98,942 | 95 |

| Actual fraud | 189 | 891 |



Out of 1,080 fraudulent transactions in the test set, the model correctly identified 891.



Precision and recall are particularly important because the dataset is highly imbalanced. Accuracy alone would not adequately describe fraud detection performance.



\### 5.3 Isolation Forest Validation Results



| Metric | Result |

|---|---:|

| Accuracy | 99.15% |

| Precision | 61.03% |

| Recall | 63.75% |

| F1-score | 62.36% |

| Specificity | 99.55% |

| PR-AUC | 0.6718 |

| ROC-AUC | 0.9886 |

| False Positive Rate | 0.4530% |



\### 5.4 Combined Detection Analysis



Validation results demonstrate how the two detection mechanisms complement each other.



| Detection outcome | Transactions | Fraud transactions |

|---|---:|---:|

| Neither model flagged | 100,291 | 138 |

| Anomaly only | 450 | 40 |

| Both models flagged | 720 | 674 |

| Fraud model only | 332 | 268 |



\- XGBoost detected 942 of 1,120 validation fraud cases (84.11%).

\- The combined detection union identified 982 of 1,120 cases (87.68%).

\- The combined system flagged 1,502 transactions, including 520 legitimate transactions.



The supervised classifier remains the primary fraud detector, while anomaly detection expands the pool of transactions available for investigation.



\## 6. Explainable AI — SHAP



ARGUS integrates SHAP (SHapley Additive exPlanations) to improve model interpretability.



SHAP helps identify which features influence the model's predictions and in which direction.



\### Global Feature Importance



Global feature importance highlights features that contribute substantially to model predictions across the evaluated transactions.



!\[SHAP Global Feature Importance](outputs/figures/shap/shap\_global\_importance.png)



\### SHAP Summary Plot



The beeswarm visualization displays feature impact distributions across multiple predictions.



!\[SHAP Summary Beeswarm](outputs/figures/shap/shap\_summary\_beeswarm.png)



\### Local Explanation — Critical Fraud



This visualization illustrates how individual feature contributions influence a high-risk prediction.



!\[Critical Fraud SHAP Waterfall](outputs/figures/shap/shap\_waterfall\_critical\_fraud.png)



\### Local Explanation — Legitimate Transaction



This example illustrates the feature contributions associated with a legitimate transaction.



!\[Legitimate Transaction SHAP Waterfall](outputs/figures/shap/shap\_waterfall\_low\_legitimate.png)



\*\*Interpretation note:\*\* Local SHAP contributions are expressed in the model's raw margin/log-odds space, not as percentage-point changes in fraud probability. They explain model behaviour and associations, not causation.



\## 7. Backend and Database



\### FastAPI



ARGUS uses FastAPI to expose model inference and transaction validation functionality.



| Endpoint | Method | Purpose |

|---|---|---|

| `/` | GET | Backend information |

| `/health` | GET | Application health |

| `/health/database` | GET | MySQL connectivity |

| `/api/v1/predictions/model-status` | GET | Model availability |

| `/api/v1/predictions/validate` | POST | Transaction validation |

| `/api/v1/predictions/predict` | POST | Fraud prediction |



Interactive API documentation is available at:



`http://127.0.0.1:8000/docs`



\### MySQL Persistence



SQLAlchemy connects the backend to MySQL.



The database stores:



\- Transaction information.

\- Prediction results.

\- Fraud probability and anomaly score.

\- Classification and risk information.

\- Prediction metadata.



The system uses transaction and prediction-result tables with relational integrity. Prediction persistence uses an atomic database transaction to prevent partial writes.



Duplicate transaction IDs and invalid requests are handled through API error responses.



\## 8. Streamlit Dashboard



The Streamlit frontend communicates with FastAPI through an HTTP API client.



It does not independently load the machine learning models.



The dashboard provides access to:



\- Model status.

\- Transaction input.

\- Fraud probability.

\- Anomaly score.

\- Fraud classification.

\- Risk level.

\- Classification and anomaly thresholds.

\- SHAP-based prediction explanations.



The API client includes timeout, connection, and HTTP error handling.



\## 9. Project Structure



```text

argus-sentinel/

│

├── backend/

│   ├── main.py

│   ├── routes/

│   │   └── predictions.py

│   ├── schemas/

│   │   └── transaction.py

│   └── services/

│       ├── historical\_feature\_service.py

│       └── prediction\_service.py

│

├── frontend/

│   ├── app.py

│   └── api\_client.py

│

├── src/

│   ├── data\_processing/

│   │   ├── cleaning.py

│   │   ├── clean\_transactions.py

│   │   ├── create\_temporal\_split.py

│   │   ├── feature\_engineering.py

│   │   ├── eda.py

│   │   └── validation and analysis scripts

│   ├── models/

│   │   ├── xgboost\_model.py

│   │   ├── isolation\_forest.py

│   │   ├── random\_forest.py

│   │   ├── logistic\_regression.py

│   │   ├── threshold\_optimization.py

│   │   ├── fraud\_risk\_scoring.py

│   │   └── SHAP explainability and evaluation scripts

│   └── database/

│       └── connection.py

│

├── models/

│   ├── xgboost\_default.joblib

│   ├── isolation\_forest.joblib

│   └── preprocessor.joblib

│

├── outputs/

│   ├── figures/

│   │   └── EDA and SHAP visualizations

│   └── reports/

│       └── Selected evaluation and explainability reports

│

├── data/

│   └── README.md

│

├── test\_database\_rollback.py

├── test\_db.py

├── test\_historical\_feature\_service.py

├── test\_live\_shap.py

├── test\_prediction\_service.py

├── test\_schema.py

│

├── requirements.txt

├── .env.example

├── .gitignore

└── README.md

```



\*\*Note:\*\* The dataset, generated intermediate files, experimental model artifacts, and Python cache files are excluded from version control.



\## 10. Installation and Execution



\### Prerequisites



\- Python

\- MySQL Server

\- Git

\- pip



\### Step 1 — Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/argus-sentinel.git

cd argus-sentinel

```



Replace `YOUR\_USERNAME` with your GitHub username.



\### Step 2 — Create a virtual environment



```bash

python -m venv venv

```



Activate it on Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### Step 3 — Install dependencies



```bash

pip install -r requirements.txt

```



\### Step 4 — Configure environment variables



Create a `.env` file in the project root using `.env.example` as a template.



Configure the following variables:



```env

DB\_HOST=localhost

DB\_PORT=3306

DB\_NAME=bank\_fraud\_db

DB\_USER=your\_database\_username

DB\_PASSWORD=your\_database\_password

```



The database password is required.



Configure MySQL and ensure that the application database and required tables are available before starting the backend.



Never commit `.env` or real database credentials.



\### Step 5 — Start the FastAPI backend



From the project root:



```bash

uvicorn backend.main:app --reload

```



Backend address:



`http://127.0.0.1:8000`



API documentation:



`http://127.0.0.1:8000/docs`



\### Step 6 — Start the Streamlit frontend



Open another terminal, activate the virtual environment, and run:



```bash

streamlit run frontend/app.py

```



The frontend uses `http://127.0.0.1:8000` as its default API address.



To configure a different backend address, set `API\_BASE\_URL` in the frontend process environment.



\*\*Note:\*\* The inference model artifacts in `models/` must be present, and the MySQL schema must be configured. Dataset files are required for the data-processing and training workflows, but are not included in this repository.



\## 11. Testing and Validation



The project includes tests and validation scripts covering important system behaviours.



Areas tested include:



\- Model inference consistency.

\- Historical feature computation.

\- Exclusion of same-step and future transactions.

\- Database transaction consistency.

\- Duplicate transaction handling.

\- Invalid input validation.

\- Atomic database rollback.

\- API and Streamlit prediction consistency.

\- High-risk fraud prediction.

\- Anomaly-only detection.

\- Live SHAP explanations and additivity validation.



The project uses `pytest` and HTTP testing utilities.



Run the available test suite from the project root:



```bash

pytest -v

```



\## 12. Limitations



ARGUS is an experimental fraud detection and risk intelligence project developed using synthetic BankSim data.



Important limitations include:



1\. BankSim is synthetic and does not represent every characteristic of real banking transactions.

2\. Model performance on synthetic data does not guarantee performance on real financial systems.

3\. Risk thresholds are project-specific and are not established banking standards.

4\. Model explanations describe learned associations, not causal relationships.

5\. The application has not been hardened or certified for production financial deployment.



\## 13. Future Improvements



Potential areas of further development include:



\- Real-world transaction data evaluation.

\- Concept drift and model performance monitoring.

\- Probability calibration.

\- Real-time streaming transaction ingestion.

\- Advanced customer-merchant graph features.

\- Improved authentication and authorization.

\- Production deployment and monitoring.

\- Automated model retraining and version management.



\## 14. Technology Stack



\*\*Programming:\*\* Python



\*\*Data Processing:\*\* Pandas, NumPy



\*\*Machine Learning:\*\* Scikit-learn, XGBoost



\*\*Anomaly Detection:\*\* Isolation Forest, Local Outlier Factor (experimental)



\*\*Explainable AI:\*\* SHAP



\*\*Backend:\*\* FastAPI, Pydantic



\*\*Database:\*\* MySQL, SQLAlchemy, PyMySQL



\*\*Frontend:\*\* Streamlit



\*\*Visualization:\*\* Matplotlib, Seaborn, Plotly



\*\*Testing:\*\* Pytest, HTTPX



\*\*Model Persistence:\*\* Joblib



\---



\## 15. Project Identity



\*\*ARGUS — Intelligent Financial Fraud Detection \& Risk Intelligence System\*\*



\*Every Transaction Watched. Every Threat Investigated.\*



Developed as an end-to-end machine learning and software engineering project exploring fraud detection, anomaly intelligence, explainable AI, and backend integration.


---

## 📸 Application Screenshots

ARGUS provides an interactive fraud detection dashboard, transaction-level risk assessment, and investigation capabilities.

### 1. Main Dashboard

Overview of fraud activity, transaction patterns, and financial risk indicators.

![ARGUS Main Dashboard](docs/screenshot/main-dashboard.png)

### 2. Critical Transaction Detection

Transaction-level fraud assessment showing fraud probability, anomaly score, and risk classification.

![ARGUS Critical Transaction](docs/screenshot/critical-transaction.png)

### 3. Live Transaction Prediction

Demonstration of the live prediction workflow and model-generated risk assessment.

![ARGUS Live Prediction](docs/screenshot/live-prediction.png)

### 4. Transaction Analysis

Transaction-level analysis supporting fraud investigation and risk monitoring.

![ARGUS Transaction Analysis](docs/screenshot/transaction-analysis.png)


\*\*Repository:\*\* `argus-sentinel`

