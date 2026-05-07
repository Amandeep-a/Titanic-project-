import os
import io
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from utils import preprocess_data, generate_shap_plot, get_prediction_explanation
from models import db, PredictionRecord
import logging
import plotly.express as px

app = Flask(__name__)

# ================== CONFIGURATION ==================
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///titanic.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
MODEL_PATH = "titanic_model.pkl"
SHAP_PATH = "shap_explainer.pkl"
DATA_PATH = "titanic.csv"

# Initialize DB
db.init_app(app)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ================== INITIALIZATION ==================
with app.app_context():
    db.create_all()

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    features = model_data['features']
    logging.info(f"Model {model_data.get('model_name', 'Unknown')} loaded successfully.")
except Exception as e:
    logging.error(f"Error loading model: {e}")
    model_data = None

try:
    shap_explainer = joblib.load(SHAP_PATH)
    logging.info("SHAP explainer loaded successfully.")
except Exception as e:
    logging.warning(f"Error loading SHAP explainer (might not be trained yet): {e}")
    shap_explainer = None

try:
    df_raw = pd.read_csv(DATA_PATH)
except Exception as e:
    logging.error(f"Error loading training data for analytics: {e}")
    df_raw = pd.DataFrame()

# ================== WEB ROUTES ==================

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predictor')
def predictor():
    stats = {}
    if not df_raw.empty:
        stats = {
            'total': len(df_raw),
            'survived_rate': round((df_raw['Survived'].sum() / len(df_raw)) * 100, 1),
            'male_count': int((df_raw['Sex'] == 'male').sum()),
            'female_count': int((df_raw['Sex'] == 'female').sum()),
        }
    return render_template('predictor.html', stats=stats)

@app.route('/analytics')
def analytics():
    stats = {}
    plot_class = ""
    plot_sex = ""
    plot_age = ""
    
    if not df_raw.empty:
        stats = {
            'total': len(df_raw),
            'survived_rate': round((df_raw['Survived'].sum() / len(df_raw)) * 100, 1),
            'male_count': int((df_raw['Sex'] == 'male').sum()),
            'female_count': int((df_raw['Sex'] == 'female').sum()),
        }
        
        df_plot = df_raw.copy()
        df_plot['Survived'] = df_plot['Survived'].map({0: 'Not Survived', 1: 'Survived'})
        
        fig1 = px.histogram(df_plot, x='Pclass', color='Survived', barmode='group', 
                            color_discrete_sequence=['#ef553b', '#00cc96'])
        fig1.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
        plot_class = fig1.to_html(full_html=False, include_plotlyjs=False)
        
        fig2 = px.histogram(df_plot, x='Sex', color='Survived', barmode='group',
                            color_discrete_sequence=['#ef553b', '#00cc96'])
        fig2.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
        plot_sex = fig2.to_html(full_html=False, include_plotlyjs=False)
        
        fig3 = px.histogram(df_plot, x='Age', color='Survived', nbins=20,
                            color_discrete_sequence=['#ef553b', '#00cc96'])
        fig3.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
        plot_age = fig3.to_html(full_html=False, include_plotlyjs=False)
        
    return render_template('analytics.html', stats=stats, plot_class=plot_class, plot_sex=plot_sex, plot_age=plot_age)

@app.route('/predict', methods=['POST'])
def predict():
    if not model_data:
        return render_template('error.html', message="Model not loaded. Please train the model first.")
    
    try:
        input_data = {
            'Pclass': int(request.form['pclass']),
            'Sex': request.form['sex'],
            'Age': float(request.form['age']),
            'Fare': float(request.form['fare']),
            'SibSp': int(request.form.get('sibsp', 0)),
            'Parch': int(request.form.get('parch', 0)),
            'Embarked': request.form.get('embarked', 'S')
        }
        
        input_df = pd.DataFrame([input_data])
        X_processed, processed_df = preprocess_data(input_df, model_data)
        
        prediction = int(model.predict(X_processed)[0])
        probability = float(model.predict_proba(X_processed)[0][1]) # Probability of survival (class 1)
        
        # Save to DB
        record = PredictionRecord(
            pclass=input_data['Pclass'],
            sex=input_data['Sex'],
            age=input_data['Age'],
            fare=input_data['Fare'],
            sibsp=input_data['SibSp'],
            parch=input_data['Parch'],
            embarked=input_data['Embarked'],
            prediction=prediction,
            probability=probability
        )
        db.session.add(record)
        db.session.commit()
        
        # Explainable AI (SHAP)
        shap_plot_filename = None
        if shap_explainer:
            shap_plot_filename = generate_shap_plot(X_processed, features, shap_explainer, record.id)
            
        fallback_explanation = get_prediction_explanation(input_data, model)
        
        return render_template('result.html', 
                               prediction=prediction, 
                               probability=probability, 
                               input_data=input_data,
                               shap_plot=shap_plot_filename,
                               explanation=fallback_explanation)

    except Exception as e:
        logging.error(f"Prediction Error: {e}")
        return render_template('error.html', message=str(e))

@app.route('/admin')
def admin():
    # Admin dashboard showing predictions
    predictions = PredictionRecord.query.order_by(PredictionRecord.timestamp.desc()).limit(100).all()
    return render_template('admin.html', predictions=predictions)

@app.route('/admin/download')
def download_history():
    predictions = PredictionRecord.query.all()
    df = pd.DataFrame([p.to_dict() for p in predictions])
    if df.empty:
        return "No data to download", 404
        
    csv_data = df.to_csv(index=False)
    return send_file(
        io.BytesIO(csv_data.encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="prediction_history.csv"
    )

# ================== REST API ROUTES ==================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not model_data:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON payload provided"}), 400
            
        required_fields = ['Pclass', 'Sex', 'Age', 'Fare']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        input_data = {
            'Pclass': int(data['Pclass']),
            'Sex': str(data['Sex']),
            'Age': float(data['Age']),
            'Fare': float(data['Fare']),
            'SibSp': int(data.get('SibSp', 0)),
            'Parch': int(data.get('Parch', 0)),
            'Embarked': str(data.get('Embarked', 'S'))
        }
        
        input_df = pd.DataFrame([input_data])
        X_processed, processed_df = preprocess_data(input_df, model_data)
        
        prediction = int(model.predict(X_processed)[0])
        probability = float(model.predict_proba(X_processed)[0][1])
        
        # Save to DB
        record = PredictionRecord(
            pclass=input_data['Pclass'],
            sex=input_data['Sex'],
            age=input_data['Age'],
            fare=input_data['Fare'],
            sibsp=input_data['SibSp'],
            parch=input_data['Parch'],
            embarked=input_data['Embarked'],
            prediction=prediction,
            probability=probability
        )
        db.session.add(record)
        db.session.commit()
        
        return jsonify({
            "status": "success",
            "prediction": "Survived" if prediction == 1 else "Not Survived",
            "prediction_code": prediction,
            "survival_probability": round(probability, 4),
            "prediction_id": record.id
        })
        
    except Exception as e:
        logging.error(f"API Error: {e}")
        return jsonify({"error": str(e), "status": "failed"}), 400

@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model_data is not None,
        "database_connected": True
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)