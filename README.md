# Employee Layoff Prediction — Project Scaffold
Generated scaffold and synthetic dataset.

**Data**: data/synthetic_employee_data.csv (longitudinal, monthly snapshots per employee)

**Quick start**:
1. (Optional) Inspect dataset: `pandas.read_csv('data/synthetic_employee_data.csv')`
2. Preprocess: `python src/preprocess.py` -> creates models/*.npy and scaler/encoder
3. Train: `python src/train.py` -> saves models/best_model.h5
4. Evaluate: `python src/evaluate.py`
5. Serve API: `uvicorn src.api:app --reload`
6. Streamlit demo: `streamlit run src/streamlit_app.py`
