import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
import shap

# Create static directories for plots
os.makedirs('static/images', exist_ok=True)
os.makedirs('static/images/shap_plots', exist_ok=True)

def train_model():
    print("Loading dataset...")
    df = pd.read_csv('titanic.csv')
    
    # ==========================================
    # 1. Advanced Feature Engineering
    # ==========================================
    print("Performing feature engineering...")
    
    # Extract Title from Name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    # Group Rare Titles
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # FamilySize and IsAlone
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = 0
    df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    
    # --- New Feature: Fare Per Person ---
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    # --- Handling Missing Values ---
    # Fill Age with median based on Pclass and Title
    df['Age'] = df.groupby(['Pclass', 'Title'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # --- New Feature: Age Group Binning ---
    # Binning age into groups
    bins = [0, 12, 18, 35, 60, 120]
    labels = ['Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
    df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels)
    
    # Fill Embarked with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Fill Fare with median
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['FarePerPerson'] = df['FarePerPerson'].fillna(df['FarePerPerson'].median())
    
    # ==========================================
    # 2. Encoding & Scaling
    # ==========================================
    print("Encoding features...")
    le_sex = LabelEncoder()
    df['Sex'] = le_sex.fit_transform(df['Sex']) # male: 1, female: 0
    
    le_embarked = LabelEncoder()
    df['Embarked'] = le_embarked.fit_transform(df['Embarked'])
    
    le_title = LabelEncoder()
    df['Title'] = le_title.fit_transform(df['Title'])
    
    le_agegroup = LabelEncoder()
    df['AgeGroup'] = le_agegroup.fit_transform(df['AgeGroup'])
    
    # Feature Selection
    features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'FamilySize', 'IsAlone', 'Title', 'FarePerPerson', 'AgeGroup']
    X = df[features]
    y = df['Survived']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # ==========================================
    # 3. Model Training & Hyperparameter Tuning
    # ==========================================
    print("Training models with GridSearchCV...")
    
    models = {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=1000, random_state=42),
            'params': {'C': [0.1, 1.0, 10.0]}
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, None]}
        },
        'XGBoost': {
            'model': XGBClassifier(eval_metric='logloss', random_state=42),
            'params': {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.1, 0.2]}
        },
        'SVM': {
            'model': SVC(probability=True, random_state=42),
            'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
        }
    }
    
    best_model = None
    best_score = 0
    best_model_name = ""
    results = []
    
    for name, config in models.items():
        print(f"Tuning {name}...")
        grid = GridSearchCV(config['model'], config['params'], cv=5, scoring='accuracy', n_jobs=-1)
        grid.fit(X_train_scaled, y_train)
        
        y_pred = grid.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'Best Params': grid.best_params_
        })
        
        if acc > best_score:
            best_score = acc
            best_model = grid.best_estimator_
            best_model_name = name
            
    print("\nModel Comparison Table:")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    print(f"\nBest Model selected: {best_model_name} with Accuracy: {best_score:.4f}")
    
    # ==========================================
    # 4. Evaluation Plots
    # ==========================================
    print("Generating evaluation plots...")
    y_pred_best = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred_best)
    
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Survived', 'Survived'], yticklabels=['Not Survived', 'Survived'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.savefig('static/images/confusion_matrix.png')
    plt.close()

    # Feature Importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)
        plt.figure(figsize=(8,6))
        plt.title('Feature Importances')
        plt.barh(range(len(indices)), importances[indices], color='b', align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.savefig('static/images/feature_importance.png')
        plt.close()

    # ==========================================
    # 5. Explainable AI (SHAP)
    # ==========================================
    print("Generating SHAP explainer...")
    # Using a TreeExplainer for Tree-based models or KernelExplainer/LinearExplainer for others
    # XGBoost and RandomForest are Tree-based.
    
    # We will compute SHAP values on X_train to create the explainer
    X_train_df = pd.DataFrame(X_train_scaled, columns=features)
    
    if best_model_name in ['Random Forest', 'XGBoost']:
        explainer = shap.TreeExplainer(best_model)
    elif best_model_name == 'Logistic Regression':
        explainer = shap.LinearExplainer(best_model, X_train_df)
    else:
        # SVM is usually KernelExplainer, which can be slow. 
        # Using a sample of background data for KernelExplainer
        background = shap.kmeans(X_train_df, 10)
        explainer = shap.KernelExplainer(best_model.predict_proba, background)
        
    # Generate summary plot for documentation/dashboard
    shap_values = explainer.shap_values(X_train_df)
    plt.figure(figsize=(10, 8))
    
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_train_df, show=False)
    else:
        shap.summary_plot(shap_values, X_train_df, show=False)
        
    plt.tight_layout()
    plt.savefig('static/images/shap_summary.png')
    plt.close()
    
    # ==========================================
    # 6. Save Artifacts
    # ==========================================
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'le_sex': le_sex,
        'le_embarked': le_embarked,
        'le_title': le_title,
        'le_agegroup': le_agegroup,
        'features': features,
        'model_name': best_model_name,
        'metrics': {
            'accuracy': float(best_score),
            'precision': float(precision_score(y_test, y_pred_best)),
            'recall': float(recall_score(y_test, y_pred_best)),
            'f1': float(f1_score(y_test, y_pred_best))
        }
    }
    
    joblib.dump(model_data, 'titanic_model.pkl')
    
    # Save the SHAP explainer
    # We might just save the explainer object, but depending on the explainer type, it's safer to recreate it or just save it.
    joblib.dump(explainer, 'shap_explainer.pkl')
    
    print("\nModel, preprocessing objects, and SHAP explainer saved successfully.")

if __name__ == "__main__":
    train_model()
