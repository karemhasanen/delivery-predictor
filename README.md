# 🚚 Delivery Outcome Predictor

An end-to-end Machine Learning pipeline that predicts whether e-commerce shipments will arrive late (or on time) based on operational factors such as discounts offered, cost, warehouse block, shipment mode, and customer profile. 

This project is built using Python, Scikit-Learn, XGBoost, SHAP, and FastAPI, designed to demonstrate a production-ready machine learning service.

---

## 📁 Project Structure

```
delivery-predictor/
├── api/
│   └── main.py             # FastAPI REST service
├── data/
│   └── shipping_data.csv   # Raw dataset (~11k records)
├── models/
│   ├── best_model.pkl      # Saved Random Forest classifier
│   ├── scaler.pkl          # Saved Standard Scaler (if needed)
│   └── preprocessor_meta.pkl # Saved categories LabelEncoders & training medians
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # EDA & modeling sandbox
├── plots/
│   ├── model_comparison.png # Accuracy & ROC-AUC comparison
│   ├── confusion_matrix.png # Confusion matrix of the best model
│   └── shap_feature_importance.png # SHAP explainability plot
├── src/
│   ├── preprocess.py       # Preprocessing & feature engineering utilities
│   ├── train.py            # Training pipeline script
│   └── predict.py          # CLI prediction / inference helper
├── requirements.txt        # Python package dependencies
├── .gitignore              # Files ignored by Git
└── README.md               # Project documentation (this file)
```

---

## 📈 Model Performance & Comparison

Three classifiers were trained and evaluated on an 80/20 train/test split. The metrics achieved on the test set are:

| Model | Accuracy | ROC-AUC |
| :--- | :---: | :---: |
| **Random Forest (Best Model)** | **66.14%** | **0.7331** |
| XGBoost | 66.05% | 0.7322 |
| Logistic Regression | 64.50% | 0.7290 |

- The **Random Forest** classifier was selected as the best-performing model based on the ROC-AUC score and saved for production serving.
- Model performance plots are available under the `plots/` directory.

---

## ⚙️ Engineered Features

To improve prediction performance, the pipeline engineers **4 custom domain features**:
1. **`discount_per_weight`**: The discount offered divided by weight (gms) + 1. High discount-to-weight ratios are strong predictors of delayed shipments.
2. **`is_high_value`**: Flag (1/0) indicating whether the product cost is above the training set median ($185.0).
3. **`is_repeat_customer`**: Flag (1/0) indicating if the customer has more prior purchases than the training set median (3 purchases).
4. **`is_heavy`**: Flag (1/0) indicating whether the shipment weight exceeds 4,000 grams.

---

## 🚀 How to Run the Project

### 1. Installation

Create a virtual environment and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Model Training

Run the training pipeline to evaluate models, generate visualization plots, and export the trained model artifacts:
```bash
cd src
python train.py
```
This saves:
- Plots to `plots/`
- Model artifacts to `models/`

### 3. Run Inference CLI

Test the model prediction locally with a single raw input sample:
```bash
cd src
python predict.py
```

### 4. Start the FastAPI Web Service

Run the API locally using Uvicorn:
```bash
cd api
python -m uvicorn main:app --reload --port 8000
```
- Interactive API documentation will be available at: http://127.0.0.1:8000/docs
- Health check endpoint: http://127.0.0.1:8000/health

---

## 📬 API Sample Payload

### Request (`POST http://127.0.0.1:8000/predict`)
```json
{
  "Warehouse_block": "A",
  "Mode_of_Shipment": "Flight",
  "Customer_care_calls": 4,
  "Customer_rating": 3,
  "Cost_of_the_Product": 177.0,
  "Prior_purchases": 3,
  "Product_importance": "low",
  "Gender": "F",
  "Discount_offered": 44.0,
  "Weight_in_gms": 1233
}
```

### Response
```json
{
  "prediction": "Late",
  "late_probability": 1.0
}
```

---

## 📤 Upload to GitHub

To upload this repository to your GitHub account:

1. **Create a new repository** on GitHub (do not initialize it with a README or gitignore).
2. **Link this local repository** and push the code:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
   git branch -M main
   git push -u origin main
   ```
