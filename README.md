# Titanic ML Prediction System (Production-Ready)

This is a complete, end-to-end Machine Learning web application that predicts passenger survival on the Titanic. It goes beyond a simple student project and incorporates industry-standard practices, including an advanced machine learning pipeline, Explainable AI (SHAP), a responsive UI, database integration, and a REST API.

## Features

- **Advanced ML Pipeline:** Includes feature engineering (Age Binning, Fare per Person, Title extraction), GridSearchCV for hyperparameter tuning, and evaluates multiple algorithms (Random Forest, XGBoost, Logistic Regression, SVM).
- **Explainable AI (XAI):** Uses SHAP (SHapley Additive exPlanations) to provide individual prediction explanations, visualized dynamically via Waterfall plots.
- **REST API:** A fully functional `/api/predict` endpoint that accepts JSON and returns JSON for integration into other apps.
- **Database Tracking:** An SQLite database via Flask-SQLAlchemy logs every prediction, timestamp, and input for analytics and auditing.
- **Admin Dashboard:** A view to see prediction history and download data as a CSV.
- **Modern UI:** Built with Bootstrap 5, featuring form validation, dynamic progress bars, and a Dark/Light theme toggle.

## Tech Stack

- **Backend:** Python, Flask, Flask-SQLAlchemy
- **Machine Learning:** Scikit-Learn, XGBoost, SHAP, Pandas, NumPy
- **Frontend:** HTML, CSS (Bootstrap 5), JavaScript
- **Server:** Gunicorn (Deployment ready)

## How to Run Locally

1. **Install Requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model (Optional but recommended):**
   ```bash
   python train_model.py
   ```
   *This will run GridSearchCV, save the best model (`titanic_model.pkl`), generate the SHAP explainer (`shap_explainer.pkl`), and generate performance plots in `static/images/`.*

3. **Run the Flask App:**
   ```bash
   python app.py
   ```
   *The app will be available at `http://localhost:5000`.*

## REST API Usage

**Endpoint:** `POST /api/predict`

**Headers:** `Content-Type: application/json`

**Body:**
```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22.0,
  "Fare": 7.25,
  "SibSp": 1,
  "Parch": 0,
  "Embarked": "S"
}
```

## Deployment

This project includes a `Procfile` and `gunicorn` in `requirements.txt` making it ready for deployment on platforms like Render or Heroku.

**Render Deployment:**
1. Connect your GitHub repository.
2. Build Command: `pip install -r requirements.txt`
3. Start Command: `gunicorn app:app`
