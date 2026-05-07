import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# Ensure the plot directory exists
os.makedirs('static/images/shap_plots', exist_ok=True)

def preprocess_data(df, model_data):
    """
    Apply the same preprocessing steps as used in training.
    """
    df = df.copy()
    
    # --- Feature Engineering ---
    if 'Name' in df.columns:
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace('Mlle', 'Miss')
        df['Title'] = df['Title'].replace('Ms', 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
    else:
        df['Title'] = 'Mr'
        
    if 'SibSp' in df.columns and 'Parch' in df.columns:
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = 0
        df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    else:
        df['FamilySize'] = 1
        df['IsAlone'] = 1
        
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']

    # --- Handling Missing Values ---
    df['Age'] = df['Age'].fillna(29) # Approximate median if groupby median isn't available
    
    # Age Group Binning
    bins = [0, 12, 18, 35, 60, 120]
    labels = ['Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
    df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels)
    df['AgeGroup'] = df['AgeGroup'].fillna('Young Adult') # Fallback
    
    df['Fare'] = df['Fare'].fillna(14.45)
    df['FarePerPerson'] = df['FarePerPerson'].fillna(14.45)
    df['Embarked'] = df['Embarked'].fillna('S')
    
    # --- Encoding ---
    # Use the label encoders from model_data
    df['Sex'] = df['Sex'].map({'male': 1, 'female': 0}).fillna(1)
    
    title_map = {t: i for i, t in enumerate(model_data['le_title'].classes_)}
    df['Title'] = df['Title'].map(title_map).fillna(title_map.get('Mr', 0))
    
    embarked_map = {e: i for i, e in enumerate(model_data['le_embarked'].classes_)}
    df['Embarked'] = df['Embarked'].map(embarked_map).fillna(embarked_map.get('S', 0))
    
    agegroup_map = {a: i for i, a in enumerate(model_data['le_agegroup'].classes_)}
    df['AgeGroup'] = df['AgeGroup'].map(agegroup_map).fillna(agegroup_map.get('Young Adult', 0))

    # --- Feature Selection & Scaling ---
    features = model_data['features']
    
    # Ensure all features exist
    for f in features:
        if f not in df.columns:
            df[f] = 0
            
    X = df[features]
    X_scaled = model_data['scaler'].transform(X)
    
    return X_scaled, df

def generate_shap_plot(X_scaled, features, explainer, prediction_id):
    """
    Generate and save a SHAP force/waterfall plot for a single prediction.
    """
    try:
        X_df = pd.DataFrame(X_scaled, columns=features)
        
        # Calculate SHAP values
        shap_values = explainer(X_df)
        
        # Determine the correct class or value to plot
        # For classification, we usually want the plot for class 1 (Survived)
        # Check if explainer is TreeExplainer and multi-class output
        if len(shap_values.shape) > 2:
            # Tree explainer might return shape (samples, features, classes)
            shap_value_single = shap_values[0, :, 1]
        else:
            shap_value_single = shap_values[0]
            
        plt.figure(figsize=(10, 4))
        # Use waterfall plot
        shap.plots.waterfall(shap_value_single, show=False)
        plt.tight_layout()
        
        filename = f'shap_plot_{prediction_id}.png'
        filepath = os.path.join('static/images/shap_plots', filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        
        return filename
    except Exception as e:
        print(f"Error generating SHAP plot: {e}")
        return None

def get_prediction_explanation(row, model):
    """Fallback text explanation if SHAP plot fails"""
    explanation = []
    if row.get('Sex', 1) == 0:
        explanation.append("Being female significantly increased survival chances.")
    if row.get('Pclass', 3) == 1:
        explanation.append("First-class passengers had priority during evacuation.")
    if row.get('Age', 30) < 12:
        explanation.append("Children were prioritized for lifeboats.")
        
    if not explanation:
        explanation.append("Survival was determined by various factors including passenger class, age, and fare.")
    
    return " ".join(explanation)
