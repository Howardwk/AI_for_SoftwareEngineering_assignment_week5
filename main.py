"""
Main Script: Complete AI Development Workflow for Patient Readmission Prediction

This script demonstrates the complete workflow from data preprocessing to model evaluation,
as described in the AI Development Workflow Assignment.

Author: AI Development Workflow Assignment
Date: 2024
"""

import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from model_development import ReadmissionPredictor
import warnings
warnings.filterwarnings('ignore')


def generate_sample_data(n_samples=1000, random_state=42):
    """
    Generate sample patient data for demonstration purposes.
    
    In a real scenario, this data would come from Electronic Health Records (EHRs).
    
    Args:
        n_samples (int): Number of samples to generate
        random_state (int): Random seed for reproducibility
        
    Returns:
        pd.DataFrame: Sample patient data
    """
    np.random.seed(random_state)
    
    # Generate realistic patient data
    data = {
        'patient_id': range(n_samples),
        'age': np.random.randint(18, 90, n_samples),
        'gender': np.random.choice(['M', 'F'], n_samples, p=[0.48, 0.52]),
        'length_of_stay': np.random.randint(1, 30, n_samples),
        'number_of_medications': np.random.randint(0, 15, n_samples),
        'number_of_diagnoses': np.random.randint(1, 10, n_samples),
        'insurance_type': np.random.choice(['Private', 'Medicare', 'Medicaid', 'Self-Pay'], 
                                          n_samples, p=[0.4, 0.35, 0.2, 0.05]),
        'discharge_disposition': np.random.choice(['Home', 'SNF', 'Other'], 
                                                  n_samples, p=[0.7, 0.2, 0.1]),
        'previous_admissions': np.random.randint(0, 5, n_samples),
        'comorbidity_index': np.random.uniform(0, 1, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with some correlation to features
    # Higher readmission risk for: older age, more medications, longer stay, more diagnoses
    readmission_prob = (
        0.1 + 
        0.3 * (df['age'] / 90) +
        0.2 * (df['number_of_medications'] / 15) +
        0.2 * (df['length_of_stay'] / 30) +
        0.2 * (df['number_of_diagnoses'] / 10) +
        0.3 * df['comorbidity_index'] +
        np.random.normal(0, 0.1, n_samples)
    )
    readmission_prob = np.clip(readmission_prob, 0, 1)
    df['readmitted_30_days'] = (readmission_prob > 0.5).astype(int)
    
    # Add some missing values to simulate real-world data
    missing_indices = np.random.choice(df.index, size=int(0.05 * n_samples), replace=False)
    df.loc[missing_indices, 'number_of_medications'] = np.nan
    
    return df


def main():
    """
    Main function to execute the complete AI development workflow.
    """
    print("="*80)
    print("AI DEVELOPMENT WORKFLOW: PATIENT READMISSION RISK PREDICTION")
    print("="*80)
    print("\nThis script demonstrates the complete workflow from data preprocessing")
    print("to model evaluation for predicting 30-day patient readmissions.\n")
    
    # Step 1: Generate/Load Data
    print("\n" + "="*80)
    print("STEP 1: DATA COLLECTION")
    print("="*80)
    print("Generating sample patient data...")
    df = generate_sample_data(n_samples=1000, random_state=42)
    print(f"Generated {len(df)} patient records with {len(df.columns)} features")
    print(f"Readmission rate: {df['readmitted_30_days'].mean():.2%}")
    
    # Step 2: Data Preprocessing
    print("\n" + "="*80)
    print("STEP 2: DATA PREPROCESSING")
    print("="*80)
    preprocessor = DataPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor_obj = preprocessor.preprocess_pipeline(
        df, 
        target_col='readmitted_30_days'
    )
    
    # Step 3: Model Development
    print("\n" + "="*80)
    print("STEP 3: MODEL DEVELOPMENT")
    print("="*80)
    predictor = ReadmissionPredictor(random_state=42)
    
    # Train model (set hyperparameter_tuning=False for faster execution, True for best performance)
    predictor.train_model(X_train, y_train, hyperparameter_tuning=False)
    
    # Step 4: Model Evaluation
    print("\n" + "="*80)
    print("STEP 4: MODEL EVALUATION")
    print("="*80)
    metrics = predictor.evaluate_model(X_test, y_test, X_val, y_val)
    
    # Generate predictions for visualization
    y_pred = predictor.model.predict(X_test)
    y_pred_proba = predictor.model.predict_proba(X_test)[:, 1]
    
    # Step 5: Generate Visualizations
    print("\n" + "="*80)
    print("STEP 5: GENERATING VISUALIZATIONS")
    print("="*80)
    predictor.plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png')
    predictor.plot_roc_curve(y_test, y_pred_proba, save_path='roc_curve.png')
    predictor.plot_feature_importance(top_n=10, save_path='feature_importance.png')
    
    # Step 6: Save Model
    print("\n" + "="*80)
    print("STEP 6: SAVING MODEL")
    print("="*80)
    predictor.save_model('readmission_model.pkl')
    
    # Step 7: Summary
    print("\n" + "="*80)
    print("WORKFLOW COMPLETE - SUMMARY")
    print("="*80)
    print(f"\nModel Performance Metrics:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    
    print(f"\nTop 5 Most Important Features:")
    for idx, row in predictor.feature_importances_.head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("  1. Review the generated visualizations (confusion_matrix.png, roc_curve.png, feature_importance.png)")
    print("  2. Deploy the model using the API script (api_deployment.py)")
    print("  3. Monitor model performance in production")
    print("  4. Retrain model periodically to handle concept drift")
    print("="*80)


if __name__ == "__main__":
    main()

