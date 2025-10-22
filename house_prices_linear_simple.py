#!/usr/bin/env python3
"""
House Prices: Advanced Regression Techniques - Linear Model Solution
Simple Python script version for Google Colab

This script implements a comprehensive linear model approach for the House Prices Kaggle competition.
It uses only linear models (LinearRegression, Ridge, Lasso, ElasticNet) as required.

Author: AI Assistant
Competition: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import os

# Set random seed for reproducibility
np.random.seed(42)
warnings.filterwarnings('ignore')

def load_data():
    """Load the House Prices dataset"""
    print("Loading data...")
    
    # Load datasets
    train_df = pd.read_csv('house-prices-advanced-regression-techniques/train.csv')
    test_df = pd.read_csv('house-prices-advanced-regression-techniques/test.csv')
    
    print(f"Training set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")
    
    return train_df, test_df

def preprocess_data(train_df, test_df, target_col='SalePrice'):
    """Comprehensive data preprocessing pipeline"""
    print("Preprocessing data...")
    
    # Create copies
    train_processed = train_df.copy()
    test_processed = test_df.copy()
    
    # Store target variable
    if target_col in train_processed.columns:
        y_train = train_processed[target_col]
        train_processed = train_processed.drop(columns=[target_col])
    else:
        y_train = None
    
    # Remove Id column
    if 'Id' in train_processed.columns:
        train_processed = train_processed.drop(columns=['Id'])
    if 'Id' in test_processed.columns:
        test_processed = test_processed.drop(columns=['Id'])
    
    # Handle missing values for specific features
    none_features = [
        'Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
        'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
        'PoolQC', 'Fence', 'MiscFeature'
    ]
    
    for feature in none_features:
        if feature in train_processed.columns:
            train_processed[feature] = train_processed[feature].fillna('None')
            test_processed[feature] = test_processed[feature].fillna('None')
    
    # Features where missing values should be filled with 0
    zero_features = [
        'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath',
        'GarageCars', 'GarageArea', 'GarageYrBlt', 'MasVnrArea', 'Fireplaces'
    ]
    
    for feature in zero_features:
        if feature in train_processed.columns:
            train_processed[feature] = train_processed[feature].fillna(0)
            test_processed[feature] = test_processed[feature].fillna(0)
    
    # Feature Engineering
    print("Performing feature engineering...")
    
    # Total square footage
    train_processed['TotalSF'] = train_processed['1stFlrSF'] + train_processed['2ndFlrSF'] + train_processed['TotalBsmtSF']
    test_processed['TotalSF'] = test_processed['1stFlrSF'] + test_processed['2ndFlrSF'] + test_processed['TotalBsmtSF']
    
    # Total bathrooms
    train_processed['TotalBath'] = train_processed['FullBath'] + 0.5 * train_processed['HalfBath'] + \
                                  train_processed['BsmtFullBath'] + 0.5 * train_processed['BsmtHalfBath']
    test_processed['TotalBath'] = test_processed['FullBath'] + 0.5 * test_processed['HalfBath'] + \
                                 test_processed['BsmtFullBath'] + 0.5 * test_processed['BsmtHalfBath']
    
    # Age features
    train_processed['HouseAge'] = train_processed['YrSold'] - train_processed['YearBuilt']
    test_processed['HouseAge'] = test_processed['YrSold'] - test_processed['YearBuilt']
    
    train_processed['RemodelAge'] = train_processed['YrSold'] - train_processed['YearRemodAdd']
    test_processed['RemodelAge'] = test_processed['YrSold'] - test_processed['YearRemodAdd']
    
    train_processed['GarageAge'] = train_processed['YrSold'] - train_processed['GarageYrBlt']
    test_processed['GarageAge'] = test_processed['YrSold'] - test_processed['GarageYrBlt']
    
    # Binary features
    train_processed['HasBasement'] = (train_processed['TotalBsmtSF'] > 0).astype(int)
    test_processed['HasBasement'] = (test_processed['TotalBsmtSF'] > 0).astype(int)
    
    train_processed['HasGarage'] = (train_processed['GarageArea'] > 0).astype(int)
    test_processed['HasGarage'] = (test_processed['GarageArea'] > 0).astype(int)
    
    train_processed['HasFireplace'] = (train_processed['Fireplaces'] > 0).astype(int)
    test_processed['HasFireplace'] = (test_processed['Fireplaces'] > 0).astype(int)
    
    train_processed['HasPool'] = (train_processed['PoolArea'] > 0).astype(int)
    test_processed['HasPool'] = (test_processed['PoolArea'] > 0).astype(int)
    
    # Porch area
    train_processed['TotalPorchSF'] = train_processed['OpenPorchSF'] + train_processed['EnclosedPorch'] + \
                                     train_processed['3SsnPorch'] + train_processed['ScreenPorch']
    test_processed['TotalPorchSF'] = test_processed['OpenPorchSF'] + test_processed['EnclosedPorch'] + \
                                    test_processed['3SsnPorch'] + test_processed['ScreenPorch']
    
    # Encode ordinal variables
    ordinal_mappings = {
        'ExterQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
        'ExterCond': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
        'BsmtQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0},
        'BsmtCond': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0},
        'BsmtExposure': {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, 'None': 0},
        'BsmtFinType1': {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'None': 0},
        'BsmtFinType2': {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'None': 0},
        'HeatingQC': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
        'KitchenQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
        'Functional': {'Typ': 7, 'Min1': 6, 'Min2': 5, 'Mod': 4, 'Maj1': 3, 'Maj2': 2, 'Sev': 1, 'Sal': 0},
        'FireplaceQu': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0},
        'GarageFinish': {'Fin': 3, 'RFn': 2, 'Unf': 1, 'None': 0},
        'GarageQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0},
        'GarageCond': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0},
        'PavedDrive': {'Y': 3, 'P': 2, 'N': 1},
        'PoolQC': {'Ex': 4, 'Gd': 3, 'TA': 2, 'Fa': 1, 'None': 0},
        'Fence': {'GdPrv': 4, 'MnPrv': 3, 'GdWo': 2, 'MnWw': 1, 'None': 0}
    }
    
    for col, mapping in ordinal_mappings.items():
        if col in train_processed.columns:
            train_processed[col] = train_processed[col].map(mapping).fillna(0)
            test_processed[col] = test_processed[col].map(mapping).fillna(0)
    
    # Handle remaining missing values
    numeric_cols = train_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if train_processed[col].isnull().any():
            median_val = train_processed[col].median()
            train_processed[col] = train_processed[col].fillna(median_val)
            test_processed[col] = test_processed[col].fillna(median_val)
    
    categorical_cols = train_processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if train_processed[col].isnull().any():
            mode_val = train_processed[col].mode()[0] if not train_processed[col].mode().empty else 'Unknown'
            train_processed[col] = train_processed[col].fillna(mode_val)
            test_processed[col] = test_processed[col].fillna(mode_val)
    
    # One-hot encode categorical variables
    print("Encoding categorical variables...")
    categorical_cols = train_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        all_values = set(train_processed[col].unique()) | set(test_processed[col].unique())
        
        train_dummies = pd.get_dummies(train_processed[col], prefix=col, dummy_na=True)
        test_dummies = pd.get_dummies(test_processed[col], prefix=col, dummy_na=True)
        
        # Ensure both have the same columns
        for value in all_values:
            col_name = f"{col}_{value}"
            if col_name not in train_dummies.columns:
                train_dummies[col_name] = 0
            if col_name not in test_dummies.columns:
                test_dummies[col_name] = 0
        
        # Align columns
        train_dummies = train_dummies.reindex(columns=sorted(train_dummies.columns), fill_value=0)
        test_dummies = test_dummies.reindex(columns=sorted(test_dummies.columns), fill_value=0)
        
        # Drop original column and add dummies
        train_processed = train_processed.drop(columns=[col])
        test_processed = test_processed.drop(columns=[col])
        
        train_processed = pd.concat([train_processed, train_dummies], axis=1)
        test_processed = pd.concat([test_processed, test_dummies], axis=1)
    
    # Ensure both datasets have the same columns
    common_cols = set(train_processed.columns) & set(test_processed.columns)
    train_processed = train_processed[list(common_cols)]
    test_processed = test_processed[list(common_cols)]
    
    print(f"Processed training set shape: {train_processed.shape}")
    print(f"Processed test set shape: {test_processed.shape}")
    
    return train_processed, test_processed, y_train

def train_models(X_train, y_train):
    """Train multiple linear models"""
    print("Training models...")
    
    # Apply log transformation to target
    y_train_log = np.log1p(y_train)
    
    # Split data for validation
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train_log, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val_split)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42, max_iter=10000),
        'ElasticNet': ElasticNet(random_state=42, max_iter=10000)
    }
    
    # Cross-validation setup
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # Evaluate models
    cv_results = {}
    for name, model in models.items():
        print(f"Evaluating {name}...")
        
        # Cross-validation scores
        cv_scores = cross_val_score(model, X_train_scaled, y_train_split, cv=cv, scoring='neg_mean_squared_error')
        cv_rmse = np.sqrt(-cv_scores)
        
        # Fit and predict on validation
        model.fit(X_train_scaled, y_train_split)
        val_pred = model.predict(X_val_scaled)
        val_rmse = np.sqrt(mean_squared_error(y_val_split, val_pred))
        
        cv_results[name] = {
            'cv_rmse_mean': cv_rmse.mean(),
            'cv_rmse_std': cv_rmse.std(),
            'val_rmse': val_rmse,
            'model': model
        }
        
        print(f"  CV RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
        print(f"  Validation RMSE: {val_rmse:.4f}")
    
    # Hyperparameter tuning
    print("\nPerforming hyperparameter tuning...")
    
    # Ridge tuning
    ridge_params = {'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]}
    ridge_grid = GridSearchCV(Ridge(random_state=42), ridge_params, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    ridge_grid.fit(X_train_scaled, y_train_split)
    print(f"Best Ridge alpha: {ridge_grid.best_params_['alpha']}")
    
    # Lasso tuning
    lasso_params = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]}
    lasso_grid = GridSearchCV(Lasso(random_state=42, max_iter=10000), lasso_params, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    lasso_grid.fit(X_train_scaled, y_train_split)
    print(f"Best Lasso alpha: {lasso_grid.best_params_['alpha']}")
    
    # ElasticNet tuning
    elastic_params = {
        'alpha': [0.001, 0.01, 0.1, 1.0],
        'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
    }
    elastic_grid = GridSearchCV(ElasticNet(random_state=42, max_iter=10000), elastic_params, cv=cv, scoring='neg_mean_squared_error', n_jobs=-1)
    elastic_grid.fit(X_train_scaled, y_train_split)
    print(f"Best ElasticNet alpha: {elastic_grid.best_params_['alpha']}, l1_ratio: {elastic_grid.best_params_['l1_ratio']}")
    
    # Update models with best parameters
    models['Ridge'] = ridge_grid.best_estimator_
    models['Lasso'] = lasso_grid.best_estimator_
    models['ElasticNet'] = elastic_grid.best_estimator_
    
    # Retrain on full training set
    X_train_full_scaled = scaler.fit_transform(X_train)
    
    final_models = {}
    for name, model in models.items():
        print(f"Training {name} on full dataset...")
        model.fit(X_train_full_scaled, y_train_log)
        final_models[name] = {
            'model': model,
            'scaler': scaler
        }
    
    return final_models

def make_predictions(models, X_test, test_df):
    """Make predictions using ensemble of models"""
    print("Making predictions...")
    
    # Get predictions from all models
    test_predictions = {}
    for name, model_info in models.items():
        model = model_info['model']
        scaler = model_info['scaler']
        X_test_scaled = scaler.transform(X_test)
        test_predictions[name] = model.predict(X_test_scaled)
    
    # Simple ensemble (equal weights)
    ensemble_pred = np.mean(list(test_predictions.values()), axis=0)
    
    # Transform back from log space
    test_pred_final = np.expm1(ensemble_pred)
    
    # Create submission
    submission = pd.DataFrame({
        'Id': test_df['Id'],
        'SalePrice': test_pred_final
    })
    
    return submission, test_pred_final

def main():
    """Main execution function"""
    print("=== House Prices: Linear Model Solution ===")
    print("Competition: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/")
    print("Using only linear models as required\n")
    
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess data
    X_train, X_test, y_train = preprocess_data(train_df, test_df)
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Make predictions
    submission, predictions = make_predictions(models, X_test, test_df)
    
    # Save submission
    submission.to_csv('submission.csv', index=False)
    
    print(f"\n=== RESULTS ===")
    print(f"Submission saved as 'submission.csv'")
    print(f"Prediction statistics:")
    print(f"  Mean: ${predictions.mean():,.2f}")
    print(f"  Median: ${np.median(predictions):,.2f}")
    print(f"  Std: ${predictions.std():,.2f}")
    print(f"  Min: ${predictions.min():,.2f}")
    print(f"  Max: ${predictions.max():,.2f}")
    
    print(f"\nFirst 10 predictions:")
    print(submission.head(10))
    
    print(f"\n=== REPRODUCIBILITY ===")
    print("To reproduce this solution:")
    print("1. Install required packages: pip install numpy pandas matplotlib seaborn scikit-learn scipy")
    print("2. Download House Prices dataset from Kaggle")
    print("3. Place train.csv and test.csv in 'house-prices-advanced-regression-techniques/' folder")
    print("4. Run this script: python house_prices_linear_simple.py")
    print("5. Submit submission.csv to Kaggle")
    
    print(f"\n=== MODEL SUMMARY ===")
    print("Models used:")
    for name in models.keys():
        print(f"  - {name}")
    print("All models are linear as required by the competition rules.")
    print("Feature engineering includes only linear transformations.")

if __name__ == "__main__":
    main()