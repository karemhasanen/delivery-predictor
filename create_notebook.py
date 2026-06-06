import json
import os

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 🚚 Phase 1-5: EDA and Modeling\n",
    "This notebook covers the Exploratory Data Analysis, Feature Engineering, Modeling, and SHAP explainability for predicting e-commerce delivery outcomes."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Phase 1: EDA (Exploratory Data Analysis)\n",
    "Let's load the dataset and perform basic inspection."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "df = pd.read_csv('../data/shipping_data.csv')\n",
    "\n",
    "print(\"Shape:\", df.shape)\n",
    "print(df.head())\n",
    "print(df.dtypes)\n",
    "print(df.isnull().sum())\n",
    "print(df['Reached.on.Time_Y.N'].value_counts())"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Chart 1: Delivery Rate by Shipment Mode"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(8,5))\n",
    "delivery_by_mode = df.groupby('Mode_of_Shipment')['Reached.on.Time_Y.N'].mean() * 100\n",
    "delivery_by_mode.plot(kind='bar', color=['#e74c3c','#3498db','#2ecc71'], edgecolor='black')\n",
    "plt.title('Late Delivery Rate by Shipment Mode (%)', fontsize=14)\n",
    "plt.ylabel('Late Delivery Rate (%)')\n",
    "plt.xlabel('Shipment Mode')\n",
    "plt.xticks(rotation=0)\n",
    "plt.tight_layout()\n",
    "plt.savefig('../late_delivery_by_mode.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Chart 2: Late Delivery by Warehouse Block"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(8,5))\n",
    "delivery_by_warehouse = df.groupby('Warehouse_block')['Reached.on.Time_Y.N'].mean() * 100\n",
    "delivery_by_warehouse.sort_values(ascending=False).plot(\n",
    "    kind='bar', color='#e67e22', edgecolor='black'\n",
    ")\n",
    "plt.title('Late Delivery Rate by Warehouse Block (%)', fontsize=14)\n",
    "plt.ylabel('Late Delivery Rate (%)')\n",
    "plt.xlabel('Warehouse Block')\n",
    "plt.xticks(rotation=0)\n",
    "plt.tight_layout()\n",
    "plt.savefig('../late_delivery_by_warehouse.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Chart 3: Weight Distribution by Delivery Status"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(8,5))\n",
    "df[df['Reached.on.Time_Y.N']==0]['Weight_in_gms'].hist(\n",
    "    alpha=0.6, bins=30, color='#2ecc71', label='On Time'\n",
    ")\n",
    "df[df['Reached.on.Time_Y.N']==1]['Weight_in_gms'].hist(\n",
    "    alpha=0.6, bins=30, color='#e74c3c', label='Late'\n",
    ")\n",
    "plt.title('Weight Distribution by Delivery Status', fontsize=14)\n",
    "plt.xlabel('Weight (grams)')\n",
    "plt.ylabel('Count')\n",
    "plt.legend()\n",
    "plt.tight_layout()\n",
    "plt.savefig('../weight_vs_delivery.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Chart 4: Correlation Heatmap"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(10,7))\n",
    "numeric_df = df.select_dtypes(include=[np.number])\n",
    "sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)\n",
    "plt.title('Feature Correlation Heatmap', fontsize=14)\n",
    "plt.tight_layout()\n",
    "plt.savefig('../correlation_heatmap.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Phase 2: Feature Engineering\n",
    "Creating engineered features based on domain knowledge."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# ── Engineered Features ──────────────────────────────────────────\n",
    "\n",
    "# 1. Discount per unit weight\n",
    "df['discount_per_weight'] = df['Discount_offered'] / (df['Weight_in_gms'] + 1)\n",
    "\n",
    "# 2. Is it a high value order?\n",
    "df['is_high_value'] = (df['Cost_of_the_Product'] > df['Cost_of_the_Product'].median()).astype(int)\n",
    "\n",
    "# 3. Is customer a repeat buyer?\n",
    "df['is_repeat_customer'] = (df['Prior_purchases'] > df['Prior_purchases'].median()).astype(int)\n",
    "\n",
    "# 4. Heavy shipment flag (above 4000g)\n",
    "df['is_heavy'] = (df['Weight_in_gms'] > 4000).astype(int)\n",
    "\n",
    "print(\"New features added:\", ['discount_per_weight', 'is_high_value', 'is_repeat_customer', 'is_heavy'])\n",
    "print(df.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Phase 3: Modeling"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 1: Preprocessing"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
    "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Encode categorical columns\n",
    "cat_cols = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']\n",
    "le = LabelEncoder()\n",
    "for col in cat_cols:\n",
    "    df[col] = le.fit_transform(df[col])\n",
    "\n",
    "# Define features and target\n",
    "X = df.drop(columns=['Reached.on.Time_Y.N', 'ID'])\n",
    "y = df['Reached.on.Time_Y.N']\n",
    "\n",
    "# Train/test split\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.2, random_state=42, stratify=y\n",
    ")\n",
    "\n",
    "# Scale\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n",
    "\n",
    "print(f\"Train size: {X_train.shape}, Test size: {X_test.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 2: Train 3 Models & Compare"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from xgboost import XGBClassifier\n",
    "\n",
    "models = {\n",
    "    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),\n",
    "    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42),\n",
    "    'XGBoost':             XGBClassifier(n_estimators=200, learning_rate=0.05,\n",
    "                                         max_depth=6, random_state=42,\n",
    "                                         eval_metric='logloss')\n",
    "}\n",
    "\n",
    "results = {}\n",
    "\n",
    "for name, model in models.items():\n",
    "    # LR needs scaled data, tree models don't\n",
    "    X_tr = X_train_scaled if name == 'Logistic Regression' else X_train\n",
    "    X_te = X_test_scaled  if name == 'Logistic Regression' else X_test\n",
    "\n",
    "    model.fit(X_tr, y_train)\n",
    "    preds = model.predict(X_te)\n",
    "    proba = model.predict_proba(X_te)[:, 1]\n",
    "\n",
    "    acc     = accuracy_score(y_test, preds)\n",
    "    roc     = roc_auc_score(y_test, proba)\n",
    "    results[name] = {'model': model, 'accuracy': acc, 'roc_auc': roc, 'preds': preds}\n",
    "\n",
    "    print(f\"\\n{'='*40}\")\n",
    "    print(f\"  {name}\")\n",
    "    print(f\"  Accuracy : {acc:.4f}\")\n",
    "    print(f\"  ROC-AUC  : {roc:.4f}\")\n",
    "    print(classification_report(y_test, preds))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 3: Model Comparison Chart"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "names  = list(results.keys())\n",
    "accs   = [results[n]['accuracy'] for n in names]\n",
    "aucs   = [results[n]['roc_auc']  for n in names]\n",
    "\n",
    "x = np.arange(len(names))\n",
    "width = 0.35\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(9, 5))\n",
    "bars1 = ax.bar(x - width/2, accs, width, label='Accuracy',  color='#3498db', edgecolor='black')\n",
    "bars2 = ax.bar(x + width/2, aucs, width, label='ROC-AUC',   color='#e74c3c', edgecolor='black')\n",
    "\n",
    "ax.set_title('Model Comparison: Accuracy vs ROC-AUC', fontsize=14)\n",
    "ax.set_xticks(x)\n",
    "ax.set_xticklabels(names)\n",
    "ax.set_ylim(0.5, 1.0)\n",
    "ax.legend()\n",
    "\n",
    "for bar in bars1 + bars2:\n",
    "    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,\n",
    "            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('../model_comparison.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 4: Confusion Matrix (Best Model)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Pick best model by ROC-AUC\n",
    "best_name  = max(results, key=lambda n: results[n]['roc_auc'])\n",
    "best_preds = results[best_name]['preds']\n",
    "best_model = results[best_name]['model']\n",
    "\n",
    "print(f\"\\n✅ Best Model: {best_name}\")\n",
    "\n",
    "cm = confusion_matrix(y_test, best_preds)\n",
    "plt.figure(figsize=(6,5))\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',\n",
    "            xticklabels=['On Time','Late'], yticklabels=['On Time','Late'])\n",
    "plt.title(f'Confusion Matrix — {best_name}', fontsize=13)\n",
    "plt.ylabel('Actual')\n",
    "plt.xlabel('Predicted')\n",
    "plt.tight_layout()\n",
    "plt.savefig('../confusion_matrix.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Phase 4: SHAP Feature Importance"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import shap\n",
    "\n",
    "explainer   = shap.TreeExplainer(best_model)\n",
    "shap_values = explainer(X_test)\n",
    "\n",
    "plt.figure()\n",
    "shap.summary_plot(shap_values, X_test, plot_type='bar',\n",
    "                  max_display=10, show=False)\n",
    "plt.title('Top 10 Features Driving Late Delivery (SHAP)', fontsize=13)\n",
    "plt.tight_layout()\n",
    "plt.savefig('../shap_feature_importance.png', dpi=150)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Phase 5: Save the Model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import joblib\n",
    "import os\n",
    "\n",
    "os.makedirs('../models', exist_ok=True)\n",
    "joblib.dump(best_model, '../models/best_model.pkl')\n",
    "joblib.dump(scaler,     '../models/scaler.pkl')\n",
    "joblib.dump(list(X.columns), '../models/feature_names.pkl')\n",
    "\n",
    "print(\"✅ Model, scaler, and feature list saved.\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

# Create notebooks directory
notebook_dir = os.path.join(os.path.dirname(__file__), "notebooks")
os.makedirs(notebook_dir, exist_ok=True)
notebook_path = os.path.join(notebook_dir, "01_eda_and_modeling.ipynb")

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Created notebook at: {notebook_path}")
