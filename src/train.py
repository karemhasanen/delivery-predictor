import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import shap

# Import functions from preprocess
from preprocess import load_data, engineer_features, preprocess_data

def main():
    # Set relative paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'shipping_data.csv')
    models_dir = os.path.join(base_dir, 'models')
    plots_dir = os.path.join(base_dir, 'plots')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    print("Loading data...")
    df = load_data(data_path)
    
    print("Engineering features...")
    df, medians = engineer_features(df)
    
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names, le_dict = preprocess_data(df)
    
    # Scale for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Models to train
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42),
        'XGBoost':             XGBClassifier(n_estimators=200, learning_rate=0.05,
                                             max_depth=6, random_state=42,
                                             eval_metric='logloss')
    }
    
    results = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        X_tr = X_train_scaled if name == 'Logistic Regression' else X_train
        X_te = X_test_scaled if name == 'Logistic Regression' else X_test
        
        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        
        acc = accuracy_score(y_test, preds)
        roc = roc_auc_score(y_test, proba)
        results[name] = {'model': model, 'accuracy': acc, 'roc_auc': roc, 'preds': preds}
        
        print(f"\n{'='*40}")
        print(f"  {name}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  ROC-AUC  : {roc:.4f}")
        print(classification_report(y_test, preds))
        
    # Model Comparison Chart
    names = list(results.keys())
    accs = [results[n]['accuracy'] for n in names]
    aucs = [results[n]['roc_auc'] for n in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, accs, width, label='Accuracy', color='#3498db', edgecolor='black')
    bars2 = ax.bar(x + width/2, aucs, width, label='ROC-AUC', color='#e74c3c', edgecolor='black')
    
    ax.set_title('Model Comparison: Accuracy vs ROC-AUC', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    
    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
                
    plt.tight_layout()
    comparison_chart_path = os.path.join(plots_dir, 'model_comparison.png')
    plt.savefig(comparison_chart_path, dpi=150)
    plt.close()
    print(f"Saved model comparison chart to {comparison_chart_path}")
    
    # Pick best model
    best_name = max(results, key=lambda n: results[n]['roc_auc'])
    best_model = results[best_name]['model']
    best_preds = results[best_name]['preds']
    
    print(f"\n[BEST MODEL] {best_name}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['On Time','Late'], yticklabels=['On Time','Late'])
    plt.title(f'Confusion Matrix — {best_name}', fontsize=13)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    cm_path = os.path.join(plots_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix chart to {cm_path}")
    
    # SHAP Feature Importance
    try:
        print("Calculating SHAP values...")
        if best_name in ['XGBoost', 'Random Forest']:
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer(X_test)
            
            plt.figure()
            shap.summary_plot(shap_values, X_test, plot_type='bar', max_display=10, show=False)
            plt.title(f'Top 10 Features Driving Late Delivery - SHAP ({best_name})', fontsize=13)
            plt.tight_layout()
            shap_path = os.path.join(plots_dir, 'shap_feature_importance.png')
            plt.savefig(shap_path, dpi=150)
            plt.close()
            print(f"Saved SHAP importance chart to {shap_path}")
        else:
            print("SHAP feature importance skipped (Logistic Regression is not a tree-based model).")
    except Exception as e:
        print(f"Failed to calculate/plot SHAP: {e}")
        
    # Save best model and artifacts
    model_path = os.path.join(models_dir, 'best_model.pkl')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    meta_path = os.path.join(models_dir, 'preprocessor_meta.pkl')
    
    preprocessor_meta = {
        'feature_names': feature_names,
        'le_dict': le_dict,
        'medians': medians,
        'should_scale': best_name == 'Logistic Regression'
    }
    
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(preprocessor_meta, meta_path)
    
    print(f"[SAVED] Best Model ({best_name}) saved to {model_path}")
    print(f"[SAVED] Scaler saved to {scaler_path}")
    print(f"[SAVED] Preprocessor metadata saved to {meta_path}")

if __name__ == '__main__':
    main()
