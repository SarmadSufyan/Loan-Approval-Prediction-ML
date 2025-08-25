import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, auc
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
import os



def load_data():
    """Load the Loan Approval Prediction dataset"""
    try:
        # Load dataset from the data directory
        df = pd.read_csv('data/loan_approval_dataset.csv')
        print("Dataset loaded from local directory.")
        
        # Clean column names by stripping whitespace
        df.columns = [col.strip() for col in df.columns]
        print("Column names cleaned to remove whitespace.")
        
        # Check if the dataset has the expected structure
        expected_columns = ['loan_status']  # At minimum, we need the target column
        missing_columns = [col for col in expected_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Warning: The dataset is missing expected columns: {missing_columns}")
            print("Please ensure the dataset contains a 'loan_status' column for the target variable.")
            return None
            
        # Check if loan_status is binary (for binary classification)
        if df['loan_status'].nunique() != 2:
            print(f"Warning: 'loan_status' column has {df['loan_status'].nunique()} unique values, expected 2 for binary classification.")
            print(f"Unique values: {df['loan_status'].unique()}")
            
            # Convert 'Approved'/'Rejected' to 1/0 if needed
            if set(df['loan_status'].unique()) == {'Approved', 'Rejected'}:
                print("Converting 'Approved'/'Rejected' to 1/0 for binary classification.")
                df['loan_status'] = df['loan_status'].map({'Approved': 1, 'Rejected': 0})
                print(f"After conversion, unique values: {df['loan_status'].unique()}")
        
        return df
    except FileNotFoundError:
        print("Dataset not found in data directory.")
        print("Please download the 'Loan-Approval-Prediction-Dataset' from Kaggle")
        print("and place it in the 'data' directory as 'loan_approval_dataset.csv'")
        return None

def explore_data(df):
    """Explore and visualize the dataset"""
    print("\n===== Dataset Information =====")
    print(f"Shape: {df.shape}")
    print("\n===== First 5 rows =====")
    print(df.head())
    print("\n===== Summary Statistics =====")
    print(df.describe())
    print("\n===== Missing Values =====")
    print(df.isnull().sum())
    print("\n===== Target Variable Distribution =====")
    print(df['loan_status'].value_counts())
    
    # For binary target (0/1), calculate percentage of positive class
    if set(df['loan_status'].unique()).issubset({0, 1}):
        print(f"Percentage of approved loans: {df['loan_status'].mean() * 100:.2f}%")
    else:
        # For categorical target, show distribution
        print("Target variable distribution:")
        for val, count in df['loan_status'].value_counts().items():
            print(f"  {val}: {count} ({count/len(df)*100:.2f}%)")
    
    # Check data types
    print("\n===== Data Types =====")
    print(df.dtypes)
    
    # Create plots directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)
    
    # Visualize target distribution
    plt.figure(figsize=(8, 6))
    # Handle both categorical and numeric target variables
    if df['loan_status'].dtype == 'object':
        sns.countplot(x='loan_status', data=df)
        plt.title('Loan Approval Distribution')
    else:
        # For numeric target, create a countplot with labels
        sns.countplot(x='loan_status', data=df)
        plt.xticks([0, 1], ['Rejected', 'Approved'])
        plt.title('Loan Approval Distribution')
    plt.savefig('plots/loan_approval_distribution.png')
    
    # Visualize numerical features
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'loan_status' in numerical_features:
        numerical_features.remove('loan_status')
    
    # Create subplots only if there are numerical features
    if numerical_features:
        num_features = len(numerical_features)
        rows = (num_features + 2) // 3  # Calculate rows needed (3 columns)
        plt.figure(figsize=(15, rows * 4))
        
        for i, feature in enumerate(numerical_features, 1):
            plt.subplot(rows, 3, i)
            sns.histplot(df[feature], kde=True)
            plt.title(f'Distribution of {feature}')
        plt.tight_layout()
        plt.savefig('plots/numerical_features_distribution.png')
    
    # Visualize categorical features
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    
    # Create subplots only if there are categorical features
    if categorical_features:
        num_cat_features = len(categorical_features)
        cat_rows = (num_cat_features + 2) // 3  # Calculate rows needed (3 columns)
        plt.figure(figsize=(15, cat_rows * 4))
        
        for i, feature in enumerate(categorical_features, 1):
            plt.subplot(cat_rows, 3, i)
            # Limit to top 10 categories if there are too many
            if df[feature].nunique() > 10:
                top_cats = df[feature].value_counts().nlargest(10).index
                sns.countplot(y=feature, data=df[df[feature].isin(top_cats)])
                plt.title(f'Top 10 Categories in {feature}')
            else:
                sns.countplot(y=feature, data=df)
                plt.title(f'Distribution of {feature}')
        plt.tight_layout()
        plt.savefig('plots/categorical_features_distribution.png')
    
    # Visualize relationship between features and target
    if numerical_features:
        num_to_show = min(6, len(numerical_features))
        rows = (num_to_show + 2) // 3  # Calculate rows needed (3 columns)
        plt.figure(figsize=(15, rows * 4))
        
        for i, feature in enumerate(numerical_features[:num_to_show], 1):
            plt.subplot(rows, 3, i)
            sns.boxplot(x='loan_status', y=feature, data=df)
            
            # Add proper labels if target is numeric
            if df['loan_status'].dtype != 'object':
                plt.xticks([0, 1], ['Rejected', 'Approved'])
                
            plt.title(f'{feature} vs Loan Status')
        plt.tight_layout()
        plt.savefig('plots/numerical_vs_target.png')
    
    return

def preprocess_data(df):
    """Preprocess the data for modeling"""
    # Make a copy of the dataframe
    df_processed = df.copy()
    
    # Convert target variable to numeric if it's categorical
    if df_processed['loan_status'].dtype == 'object':
        print("Converting categorical target variable to numeric...")
        # Use replace instead of map to avoid NaN values
        df_processed['loan_status'] = df_processed['loan_status'].replace({'Approved': 1, 'Rejected': 0})
        
        # Verify conversion
        print(f"Target variable unique values after conversion: {df_processed['loan_status'].unique()}")
        print(f"Target variable has NaN values: {df_processed['loan_status'].isna().sum()} out of {len(df_processed)}")
        
        # If there are still NaN values, we need to handle them
        if df_processed['loan_status'].isna().any():
            print("Warning: Found NaN values in target after conversion. Investigating...")
            # Print the unique values in the original column
            print(f"Original unique values in loan_status: {df['loan_status'].unique()}")
            
            # Try a different approach - use numpy where
            df_processed['loan_status'] = np.where(df['loan_status'] == 'Approved', 1, 0)
            print(f"After numpy where approach, unique values: {df_processed['loan_status'].unique()}")
            print(f"NaN values after numpy where: {df_processed['loan_status'].isna().sum()}")
    
    # Identify numerical and categorical features
    numerical_features = df_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()
    
    # Remove target variable from features
    if 'loan_status' in numerical_features:
        numerical_features.remove('loan_status')
    
    print(f"Numerical features: {numerical_features}")
    print(f"Categorical features: {categorical_features}")
    
    # Define preprocessing for numerical features
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Define preprocessing for categorical features
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Combine preprocessing steps
    transformers = []
    
    # Only add numerical transformer if there are numerical features
    if numerical_features:
        transformers.append(('num', numerical_transformer, numerical_features))
    
    # Only add categorical transformer if there are categorical features
    if categorical_features:
        transformers.append(('cat', categorical_transformer, categorical_features))
    
    preprocessor = ColumnTransformer(transformers=transformers)
    
    # Prepare features and target
    X = df_processed.drop('loan_status', axis=1)
    y = df_processed['loan_status']
    
    # Verify no NaN values in target before splitting
    if y.isna().any():
        raise ValueError(f"Target variable still contains {y.isna().sum()} NaN values after preprocessing")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, preprocessor

def train_evaluate_model(X_train, X_test, y_train, y_test, preprocessor, model_name='logistic_regression', use_smote=False):
    """Train and evaluate a model"""
    # Define the model
    if model_name == 'logistic_regression':
        model = LogisticRegression(random_state=42, max_iter=1000)
        param_grid = {
            'classifier__C': [0.01, 0.1, 1, 10, 100],
            'classifier__solver': ['liblinear', 'lbfgs']
        }
    elif model_name == 'decision_tree':
        model = DecisionTreeClassifier(random_state=42)
        param_grid = {
            'classifier__max_depth': [None, 5, 10, 15, 20],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        }
    else:
        raise ValueError("Model name must be either 'logistic_regression' or 'decision_tree'")
    
    # Create pipeline with preprocessing and model
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    # Apply SMOTE if requested ( Bonus part)
    if use_smote:
        try:
            print(f"\nApplying SMOTE for {model_name}...")
            # First preprocess the data
            X_train_preprocessed = preprocessor.fit_transform(X_train)
            
            # Check for NaN values in preprocessed data
            if np.isnan(X_train_preprocessed).any():
                print(f"Warning: Preprocessed training data contains {np.isnan(X_train_preprocessed).sum()} NaN values")
                # Replace NaN with 0 as a fallback
                X_train_preprocessed = np.nan_to_num(X_train_preprocessed)
                print("NaN values have been replaced with zeros")
            
            # Apply SMOTE (Bonus part)
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train_preprocessed, y_train)
            print(f"Data shape after SMOTE: X={X_train_resampled.shape}, y={y_train_resampled.shape}")
            print(f"Class distribution after SMOTE: {np.bincount(y_train_resampled.astype(int))}")
            
            # Train the model directly (without preprocessing in pipeline)
            model.fit(X_train_resampled, y_train_resampled)
            
            # Preprocess test data for evaluation
            X_test_preprocessed = preprocessor.transform(X_test)
            
            # Check for NaN values in preprocessed test data
            if np.isnan(X_test_preprocessed).any():
                print(f"Warning: Preprocessed test data contains {np.isnan(X_test_preprocessed).sum()} NaN values")
                # Replace NaN with 0 as a fallback
                X_test_preprocessed = np.nan_to_num(X_test_preprocessed)
                print("NaN values have been replaced with zeros")
                
            y_pred = model.predict(X_test_preprocessed)
            y_pred_proba = model.predict_proba(X_test_preprocessed)[:, 1]
        except Exception as e:
            print(f"Error applying SMOTE: {str(e)}")
            print("Falling back to standard training without SMOTE...")
            # Use GridSearchCV as fallback
            grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1')
            grid_search.fit(X_train, y_train)
            
            # Get the best model
            best_model = grid_search.best_estimator_
            
            # Make predictions
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            # Print best parameters
            print(f"\nBest parameters for {model_name}:")
            print(grid_search.best_params_)
    else:
        # Use GridSearchCV to find the best hyperparameters
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1')
        grid_search.fit(X_train, y_train)
        
        # Get the best model
        best_model = grid_search.best_estimator_
        
        # Make predictions
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Print best parameters
        print(f"\nBest parameters for {model_name}:")
        print(grid_search.best_params_)
    
    # Evaluate the model
    print(f"\n===== {model_name.replace('_', ' ').title()} {'with SMOTE' if use_smote else 'without SMOTE'} =====")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name.replace("_", " ").title()} {"with SMOTE" if use_smote else "without SMOTE"}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'plots/confusion_matrix_{model_name}_{"smote" if use_smote else "regular"}.png')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name.replace("_", " ").title()} {"with SMOTE" if use_smote else "without SMOTE"}')
    plt.legend(loc="lower right")
    plt.savefig(f'plots/roc_curve_{model_name}_{"smote" if use_smote else "regular"}.png')
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name.replace("_", " ").title()} {"with SMOTE" if use_smote else "without SMOTE"}')
    plt.legend(loc="lower left")
    plt.savefig(f'plots/pr_curve_{model_name}_{"smote" if use_smote else "regular"}.png')
    
    # Return evaluation metrics
    return {
        'model_name': model_name,
        'use_smote': use_smote,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc
    }

def compare_models(results):
    """Compare the performance of different models"""
    # Create a dataframe with results
    results_df = pd.DataFrame(results)
    
    # Plot ROC AUC comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x='model_name', y='roc_auc', hue='use_smote', data=results_df)
    plt.title('ROC AUC Comparison')
    plt.xlabel('Model')
    plt.ylabel('ROC AUC')
    plt.ylim(0, 1)
    plt.savefig('plots/roc_auc_comparison.png')
    
    # Plot PR AUC comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x='model_name', y='pr_auc', hue='use_smote', data=results_df)
    plt.title('Precision-Recall AUC Comparison')
    plt.xlabel('Model')
    plt.ylabel('PR AUC')
    plt.ylim(0, 1)
    plt.savefig('plots/pr_auc_comparison.png')
    
    # Print the best model
    best_model_idx = results_df['roc_auc'].idxmax()
    best_model = results_df.iloc[best_model_idx]
    print("\n===== Best Model =====")
    print(f"Model: {best_model['model_name'].replace('_', ' ').title()}")
    print(f"SMOTE: {'Yes' if best_model['use_smote'] else 'No'}")
    print(f"ROC AUC: {best_model['roc_auc']:.4f}")
    print(f"PR AUC: {best_model['pr_auc']:.4f}")
    
    return best_model

def main():
    """Main function to run the loan approval prediction analysis"""
    print("Starting Loan Approval Prediction Analysis...")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Explore data
    explore_data(df)
    
    # Preprocess data
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    
    # Train and evaluate models
    results = []
    
    # Logistic Regression without SMOTE
    results.append(train_evaluate_model(X_train, X_test, y_train, y_test, preprocessor, 'logistic_regression', False))
    
    # Logistic Regression with SMOTE
    results.append(train_evaluate_model(X_train, X_test, y_train, y_test, preprocessor, 'logistic_regression', True))
    
    # Decision Tree without SMOTE
    results.append(train_evaluate_model(X_train, X_test, y_train, y_test, preprocessor, 'decision_tree', False))
    
    # Decision Tree with SMOTE
    results.append(train_evaluate_model(X_train, X_test, y_train, y_test, preprocessor, 'decision_tree', True))
    
    # Compare models
    best_model = compare_models(results)
    
    print("\nLoan Approval Prediction Analysis Completed!")
    print("All visualizations have been saved to the plots directory.")

if __name__ == "__main__":
    main()
