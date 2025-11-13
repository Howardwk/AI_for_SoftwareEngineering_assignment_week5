"""
Model Development for Patient Readmission Risk Prediction

This script implements model training, hyperparameter tuning, and evaluation
for the hospital readmission prediction case study using Random Forest.

Author: AI Development Workflow Assignment
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')


class ReadmissionPredictor:
    """
    A class to handle model development for patient readmission prediction.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the predictor.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.feature_importances_ = None
        
    def train_model(self, X_train, y_train, hyperparameter_tuning=True):
        """
        Train a Random Forest classifier.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            hyperparameter_tuning (bool): Whether to perform hyperparameter tuning
            
        Returns:
            RandomForestClassifier: Trained model
        """
        print("="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        if hyperparameter_tuning:
            print("\nPerforming hyperparameter tuning...")
            # Define hyperparameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            }
            
            # Initialize base model
            base_model = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',  # Handle class imbalance
                n_jobs=-1  # Use all available CPUs
            )
            
            # Perform grid search with cross-validation
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=5,  # 5-fold cross-validation
                scoring='f1',  # Optimize for F1-score
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            
            print(f"\nBest hyperparameters: {self.best_params}")
            print(f"Best cross-validation F1-score: {grid_search.best_score_:.4f}")
            
        else:
            # Train with default parameters
            print("\nTraining model with default parameters...")
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)
        
        # Store feature importances
        self.feature_importances_ = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nModel training complete!")
        return self.model
    
    def evaluate_model(self, X_test, y_test, X_val=None, y_val=None):
        """
        Evaluate the model on test and validation sets.
        
        Args:
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            X_val (pd.DataFrame): Validation features (optional)
            y_val (pd.Series): Validation target (optional)
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions on test set
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        print("\nTest Set Performance:")
        print(f"Precision: {precision:.4f}")
        print(f"Recall (Sensitivity): {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        
        print("\nConfusion Matrix:")
        print(cm)
        print(f"\nTrue Positives (TP): {cm[1, 1]}")
        print(f"False Positives (FP): {cm[0, 1]}")
        print(f"False Negatives (FN): {cm[1, 0]}")
        print(f"True Negatives (TN): {cm[0, 0]}")
        
        # Calculate specificity
        specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        print(f"Specificity: {specificity:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Readmission', 'Readmission']))
        
        # Validation set evaluation (if provided)
        if X_val is not None and y_val is not None:
            y_val_pred = self.model.predict(X_val)
            y_val_pred_proba = self.model.predict_proba(X_val)[:, 1]
            
            val_precision = precision_score(y_val, y_val_pred)
            val_recall = recall_score(y_val, y_val_pred)
            val_f1 = f1_score(y_val, y_val_pred)
            val_roc_auc = roc_auc_score(y_val, y_val_pred_proba)
            
            print("\nValidation Set Performance:")
            print(f"Precision: {val_precision:.4f}")
            print(f"Recall: {val_recall:.4f}")
            print(f"F1-Score: {val_f1:.4f}")
            print(f"ROC-AUC: {val_roc_auc:.4f}")
        
        # Store metrics
        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'specificity': specificity,
            'confusion_matrix': cm
        }
        
        return metrics
    
    def plot_confusion_matrix(self, y_test, y_pred, save_path='confusion_matrix.png'):
        """
        Plot and save confusion matrix.
        
        Args:
            y_test (pd.Series): True labels
            y_pred (np.array): Predicted labels
            save_path (str): Path to save the plot
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['No Readmission', 'Readmission'],
            yticklabels=['No Readmission', 'Readmission']
        )
        plt.title('Confusion Matrix - Patient Readmission Prediction')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to {save_path}")
        plt.close()
    
    def plot_roc_curve(self, y_test, y_pred_proba, save_path='roc_curve.png'):
        """
        Plot and save ROC curve.
        
        Args:
            y_test (pd.Series): True labels
            y_pred_proba (np.array): Predicted probabilities
            save_path (str): Path to save the plot
        """
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Patient Readmission Prediction')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
        plt.close()
    
    def plot_feature_importance(self, top_n=20, save_path='feature_importance.png'):
        """
        Plot and save feature importance.
        
        Args:
            top_n (int): Number of top features to display
            save_path (str): Path to save the plot
        """
        if self.feature_importances_ is None:
            print("Error: Model must be trained first to get feature importances.")
            return
        
        top_features = self.feature_importances_.head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
        plt.close()
    
    def save_model(self, filepath='readmission_model.pkl'):
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            print("Error: No model to save. Train the model first.")
            return
        
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='readmission_model.pkl'):
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to load the model from
        """
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (pd.DataFrame): Features for prediction
            
        Returns:
            np.array: Predicted labels
            np.array: Predicted probabilities
        """
        if self.model is None:
            raise ValueError("Model must be trained or loaded before making predictions.")
        
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]
        
        return predictions, probabilities


# Example usage
if __name__ == "__main__":
    # This is a demonstration - in practice, load preprocessed data
    print("This script should be used with preprocessed data from data_preprocessing.py")
    print("\nExample usage:")
    print("1. Run data_preprocessing.py to preprocess your data")
    print("2. Import this module and use ReadmissionPredictor class")
    print("3. Train the model and evaluate performance")
    
    # Example workflow (commented out - requires actual data):
    """
    from data_preprocessing import DataPreprocessor
    import pandas as pd
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('patient_data.csv')
    X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessor.preprocess_pipeline(df)
    
    # Train model
    predictor = ReadmissionPredictor()
    predictor.train_model(X_train, y_train, hyperparameter_tuning=True)
    
    # Evaluate model
    metrics = predictor.evaluate_model(X_test, y_test, X_val, y_val)
    
    # Generate plots
    y_pred = predictor.model.predict(X_test)
    y_pred_proba = predictor.model.predict_proba(X_test)[:, 1]
    predictor.plot_confusion_matrix(y_test, y_pred)
    predictor.plot_roc_curve(y_test, y_pred_proba)
    predictor.plot_feature_importance()
    
    # Save model
    predictor.save_model('readmission_model.pkl')
    """

