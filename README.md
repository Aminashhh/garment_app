# Garment Team Productivity Predictor

Streamlit app for the Introduction to Machine Learning final exam (Team StitchML, Project 70).

It predicts what share of its daily target a garment factory team will deliver
(`actual_productivity`, 1.0 = 100%) with a saved KNN pipeline (StandardScaler + KNeighborsRegressor,
k = 9, distance weights) trained on the UCI dataset "Productivity Prediction of Garment Employees".

Files: `app.py` (the app), `model.joblib` (saved pipeline), `columns.joblib` (the 32 input columns), `requirements.txt`.

Run locally: `streamlit run app.py`
