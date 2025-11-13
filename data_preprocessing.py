"""
Data Preprocessing Pipeline for Patient Readmission Risk Prediction

This script handles data collection, cleaning, feature engineering, and preprocessing
for the hospital readmission prediction case study.

Author: AI Development Workflow Assignment
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    A class to handle all data preprocessing steps for patient readmission prediction.
    """
    
    def __init__(self):
        """Initialize the preprocessor with scalers and encoders."""
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.onehot_encoder = OneHotEncoder(drop='first', sparse_output=False)
        self.imputer_numeric = SimpleImputer(strategy='median')
        self.imputer_categorical = SimpleImputer(strategy='most_frequent')
        
    def load_data(self, filepath):
        """
        Load data from CSV file.
        
        Args:
            filepath (str): Path to the CSV file containing patient data
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def handle_missing_values(self, df, numeric_cols, categorical_cols):
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numeric columns: Use median imputation (robust to outliers)
        - Categorical columns: Use mode imputation
        - If >40% missing, consider dropping the feature
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names
            categorical_cols (list): List of categorical column names
            
        Returns:
            pd.DataFrame: Dataframe with imputed values
        """
        print("\nHandling missing values...")
        df_processed = df.copy()
        
        # Check for columns with >40% missing values
        missing_threshold = 0.4
        high_missing_cols = []
        for col in df_processed.columns:
            missing_pct = df_processed[col].isnull().sum() / len(df_processed)
            if missing_pct > missing_threshold:
                high_missing_cols.append(col)
                print(f"Warning: {col} has {missing_pct:.2%} missing values")
        
        # Impute numeric columns
        if numeric_cols:
            df_processed[numeric_cols] = self.imputer_numeric.fit_transform(
                df_processed[numeric_cols]
            )
            print(f"Imputed {len(numeric_cols)} numeric columns using median")
        
        # Impute categorical columns
        if categorical_cols:
            df_processed[categorical_cols] = self.imputer_categorical.fit_transform(
                df_processed[categorical_cols]
            )
            print(f"Imputed {len(categorical_cols)} categorical columns using mode")
        
        return df_processed
    
    def engineer_features(self, df):
        """
        Create new features through feature engineering.
        
        Features created:
        - Temporal features: days_since_last_admission, number_of_admissions_past_year
        - Clinical features: comorbidity_index, number_of_diagnoses, number_of_medications
        - Interaction features: age × comorbidity_index, medications × length_of_stay
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with engineered features
        """
        print("\nEngineering features...")
        df_engineered = df.copy()
        
        # Temporal features
        if 'last_admission_date' in df_engineered.columns and 'current_admission_date' in df_engineered.columns:
            df_engineered['days_since_last_admission'] = (
                pd.to_datetime(df_engineered['current_admission_date']) - 
                pd.to_datetime(df_engineered['last_admission_date'])
            ).dt.days
            # Fill missing values with a large number (no previous admission)
            df_engineered['days_since_last_admission'].fillna(9999, inplace=True)
        
        # Clinical features
        if 'diagnosis_codes' in df_engineered.columns:
            # Count number of diagnoses (assuming diagnosis_codes is a list or comma-separated string)
            df_engineered['number_of_diagnoses'] = df_engineered['diagnosis_codes'].apply(
                lambda x: len(str(x).split(',')) if pd.notna(x) else 0
            )
        
        # Comorbidity index (simplified - in practice, use Charlson Comorbidity Index)
        if 'number_of_diagnoses' in df_engineered.columns:
            df_engineered['comorbidity_index'] = np.minimum(
                df_engineered['number_of_diagnoses'] / 5,  # Normalize to 0-1 scale
                1.0
            )
        
        # Interaction features
        if 'age' in df_engineered.columns and 'comorbidity_index' in df_engineered.columns:
            df_engineered['age_comorbidity_interaction'] = (
                df_engineered['age'] * df_engineered['comorbidity_index']
            )
        
        if 'number_of_medications' in df_engineered.columns and 'length_of_stay' in df_engineered.columns:
            df_engineered['medications_stay_interaction'] = (
                df_engineered['number_of_medications'] * df_engineered['length_of_stay']
            )
        
        print(f"Created {len(df_engineered.columns) - len(df.columns)} new features")
        return df_engineered
    
    def encode_categorical_variables(self, df, categorical_cols, target_col=None):
        """
        Encode categorical variables using one-hot encoding.
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): List of categorical column names
            target_col (str): Name of target column (if encoding target)
            
        Returns:
            pd.DataFrame: Dataframe with encoded categorical variables
        """
        print("\nEncoding categorical variables...")
        df_encoded = df.copy()
        
        # One-hot encode categorical variables (excluding target if provided)
        cols_to_encode = [col for col in categorical_cols if col != target_col]
        
        if cols_to_encode:
            # Get dummies for categorical columns
            df_encoded = pd.get_dummies(
                df_encoded, 
                columns=cols_to_encode, 
                prefix=cols_to_encode,
                drop_first=True  # Avoid multicollinearity
            )
            print(f"One-hot encoded {len(cols_to_encode)} categorical columns")
        
        return df_encoded
    
    def normalize_features(self, df, numeric_cols, target_col=None):
        """
        Normalize numerical features using StandardScaler (z-score normalization).
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names to normalize
            target_col (str): Name of target column (exclude from normalization)
            
        Returns:
            pd.DataFrame: Dataframe with normalized features
        """
        print("\nNormalizing features...")
        df_normalized = df.copy()
        
        # Exclude target column from normalization
        cols_to_normalize = [col for col in numeric_cols if col != target_col]
        
        if cols_to_normalize:
            df_normalized[cols_to_normalize] = self.scaler.fit_transform(
                df_normalized[cols_to_normalize]
            )
            print(f"Normalized {len(cols_to_normalize)} numeric columns")
        
        return df_normalized
    
    def split_data(self, df, target_col, test_size=0.15, val_size=0.15, random_state=42):
        """
        Split data into training, validation, and test sets with stratification.
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Name of target column
            test_size (float): Proportion of data for test set
            val_size (float): Proportion of data for validation set
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("\nSplitting data into train/validation/test sets...")
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # First split: separate test set (15%)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        # Second split: separate train and validation from remaining data
        # Adjust val_size to account for test_size
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp
        )
        
        print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
        print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(df)*100:.1f}%)")
        print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
        print(f"Class distribution in training set: {y_train.value_counts().to_dict()}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def preprocess_pipeline(self, df, target_col='readmitted_30_days'):
        """
        Complete preprocessing pipeline.
        
        Args:
            df (pd.DataFrame): Raw input dataframe
            target_col (str): Name of target column
            
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test, preprocessor)
        """
        print("="*60)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*60)
        
        # Identify column types (this is a simplified version - adjust based on actual data)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)
        
        # Step 1: Handle missing values
        df_processed = self.handle_missing_values(df, numeric_cols, categorical_cols)
        
        # Step 2: Feature engineering
        df_engineered = self.engineer_features(df_processed)
        
        # Step 3: Encode categorical variables
        df_encoded = self.encode_categorical_variables(
            df_engineered, 
            categorical_cols, 
            target_col
        )
        
        # Step 4: Normalize features
        # Update numeric_cols after encoding (new columns may have been created)
        numeric_cols_updated = df_encoded.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols_updated:
            numeric_cols_updated.remove(target_col)
        
        df_normalized = self.normalize_features(
            df_encoded, 
            numeric_cols_updated, 
            target_col
        )
        
        # Step 5: Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            df_normalized, 
            target_col
        )
        
        print("\n" + "="*60)
        print("PREPROCESSING PIPELINE COMPLETE")
        print("="*60)
        
        return X_train, X_val, X_test, y_train, y_val, y_test, self


# Example usage
if __name__ == "__main__":
    # Create sample data for demonstration
    print("Creating sample data for demonstration...")
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = {
        'patient_id': range(n_samples),
        'age': np.random.randint(18, 90, n_samples),
        'gender': np.random.choice(['M', 'F'], n_samples),
        'length_of_stay': np.random.randint(1, 30, n_samples),
        'number_of_medications': np.random.randint(0, 15, n_samples),
        'number_of_diagnoses': np.random.randint(1, 10, n_samples),
        'insurance_type': np.random.choice(['Private', 'Medicare', 'Medicaid'], n_samples),
        'discharge_disposition': np.random.choice(['Home', 'SNF', 'Other'], n_samples),
        'previous_admissions': np.random.randint(0, 5, n_samples),
        'readmitted_30_days': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 20% readmission rate
    }
    
    df_sample = pd.DataFrame(sample_data)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Run preprocessing pipeline
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor_obj = preprocessor.preprocess_pipeline(
        df_sample, 
        target_col='readmitted_30_days'
    )
    
    print("\nPreprocessing complete! Data is ready for model training.")
    print(f"Training features shape: {X_train.shape}")
    print(f"Training target shape: {y_train.shape}")

