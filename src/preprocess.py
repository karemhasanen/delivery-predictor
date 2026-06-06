import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(filepath):
    """Loads the delivery dataset from the specified CSV path."""
    return pd.read_csv(filepath)

def engineer_features(df, medians=None):
    """
    Engineers the 4 custom domain-specific features.
    If medians are provided (for inference), it uses them. Otherwise, computes them (for training).
    """
    df = df.copy()
    
    # 1. Discount per unit weight
    df['discount_per_weight'] = df['Discount_offered'] / (df['Weight_in_gms'] + 1)
    
    # Compute or load medians
    if medians is None:
        cost_median = float(df['Cost_of_the_Product'].median())
        purchases_median = float(df['Prior_purchases'].median())
        medians = {
            'Cost_of_the_Product': cost_median,
            'Prior_purchases': purchases_median
        }
    
    # 2. Is it a high value order? (cost above median)
    df['is_high_value'] = (df['Cost_of_the_Product'] > medians['Cost_of_the_Product']).astype(int)
    
    # 3. Is customer a repeat buyer? (prior purchases above median)
    df['is_repeat_customer'] = (df['Prior_purchases'] > medians['Prior_purchases']).astype(int)
    
    # 4. Heavy shipment flag (above 4000g)
    df['is_heavy'] = (df['Weight_in_gms'] > 4000).astype(int)
    
    return df, medians

def preprocess_data(df, target_col='Reached.on.Time_Y.N'):
    """
    Encodes categorical features and splits the dataset into train and test sets.
    Returns X_train, X_test, y_train, y_test, and list of features.
    """
    df = df.copy()
    
    # Encode categorical columns
    cat_cols = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        # Convert to string to ensure clean categorical handling
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
        
    # Define features and target
    X = df.drop(columns=[target_col, 'ID'])
    y = df[target_col]
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, list(X.columns), le_dict

def preprocess_inference_data(df, le_dict, feature_names):
    """
    Preprocesses a dataframe of new orders using the saved LabelEncoder dictionary.
    Ensures all columns exist and are in the correct order.
    """
    df = df.copy()
    
    # Encode categorical columns
    cat_cols = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']
    for col in cat_cols:
        le = le_dict[col]
        # In case the string matches but casing or type differs
        val_series = df[col].astype(str)
        # Handle unseen category values by mapping them to the first known class
        known_classes = set(le.classes_)
        val_series = val_series.map(lambda s: s if s in known_classes else le.classes_[0])
        df[col] = le.transform(val_series)
        
    # Order columns as in feature_names
    return df[feature_names]
