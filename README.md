
# 🧠 Employee Layoff Prediction System

An end-to-end **machine learning system** that predicts the probability of employee layoffs using **time-series employee data**.  
The project uses an **LSTM-based deep learning model**, calibrated probabilities, and an **interactive Streamlit dashboard** for real-time risk assessment.

---

## 📌 Project Overview

Employee layoffs are rarely decided based on a single data point. Instead, they are influenced by **patterns and trends over time** such as performance history, workload, tenure, and organizational role.

This project models **temporal employee behavior** to estimate layoff risk and classify employees into **Low, Moderate, or High risk categories**.

---

## 🚀 Key Features

- 📈 **Time-Series Modeling** using LSTM (Long Short-Term Memory)
- 🧹 Robust **data preprocessing & feature engineering**
- ⚖️ **Probability calibration** using Logistic Regression
- 🛑 **Early stopping & AUC-based model selection**
- 🖥️ **Interactive Streamlit dashboard** for real-time inference
- 📦 Modular, reusable, and production-ready pipeline

---

## 🏗️ System Architecture

```
Raw Employee CSV
       │
       ▼
Preprocessing Pipeline
(sequence creation, scaling, encoding)
       │
       ▼
LSTM Model Training (PyTorch)
       │
       ▼
Probability Calibration
(Logistic Regression)
       │
       ▼
Saved Artifacts
(model, scaler, encoders)
       │
       ▼
Streamlit Dashboard
(real-time predictions)
```

---

## 📊 Input Features

### Numeric Features
- TenureYears
- Performance
- TrainingHours
- Projects
- OvertimeHours
- LastPromotionYears
- Salary

### Categorical Features
- Department (One-Hot Encoded)

---

## 🧪 Data Preprocessing

- Employee records are sorted by **EmployeeID** and **RecordMonth**
- Fixed-length sequences (default: 6 months) are created per employee
- Sliding window approach generates multiple samples per employee
- Numeric features are standardized using **StandardScaler**
- Department is encoded using **OneHotEncoder**
- Encoders and scalers are saved for inference consistency

---

## 🧠 Model Details

- **Architecture**: Multi-layer LSTM
- **Framework**: PyTorch
- **Hidden Units**: 64
- **Layers**: 2
- **Dropout**: 0.3
- **Loss Function**: BCEWithLogitsLoss
- **Optimizer**: Adam
- **Output**: Single logit per employee sequence

---

## ⚖️ Probability Calibration

To improve real-world interpretability:
- Validation logits are passed to a **Logistic Regression calibrator**
- The learned scale and bias are applied to the model output
- Produces more reliable probability estimates for decision-making

---

## 📈 Model Evaluation

- Evaluation metric: **ROC-AUC**
- Early stopping applied to prevent overfitting
- Best model selected based on validation AUC
- Final calibrated model saved for deployment

---

## 🖥️ Streamlit Dashboard

The Streamlit app allows users to:
- Upload an employee CSV file
- Automatically preprocess data
- View layoff probability per employee
- See risk classification:
  - 🟥 High Risk (≥ 0.70)
  - 🟧 Moderate Risk (0.40 – 0.69)
  - 🟩 Low Risk (< 0.40)

Results are displayed in a color-coded table for easy interpretation.

---

## 📁 Project Structure

```
├── src/
│   ├── model.py              # LSTM model definition
│   ├── preprocess.py         # Data preprocessing & sequence generation
│   ├── train.py              # Model training with early stopping
│   ├── retrain_rnn.py        # Model retraining & calibration
│   └── streamlit_app.py      # Streamlit dashboard
│
├── models/
│   ├── best_model.pt         # Trained LSTM weights
│   ├── scaler.pkl            # Feature scaler
│   ├── dept_encoder.pkl      # Department encoder
│   ├── calibrator.pkl        # Probability calibrator
│
├── README.md
```

---

## ▶️ How to Run

### 1️⃣ Install Dependencies
```bash
pip install torch scikit-learn pandas numpy streamlit joblib
```

### 2️⃣ Preprocess Data
```bash
python preprocess.py --csv employee_data.csv --out models/
```

### 3️⃣ Train Model
```bash
python train.py
```

### 4️⃣ Launch Dashboard
```bash
streamlit run streamlit_app.py
```

---

## 🧰 Tech Stack

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Streamlit

---

## 📌 Use Cases

- HR analytics & workforce planning
- Early identification of layoff risk
- Decision-support systems
- Temporal modeling of employee behavior

---

## 📄 License

This project is for academic and educational purposes.

---

## 👤 Author

Developed by **Sharon Lal**
