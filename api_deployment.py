"""
API Deployment for Patient Readmission Risk Prediction Model

This script creates a Flask REST API for deploying the trained readmission prediction model.
It demonstrates how to integrate the model into a hospital's system while ensuring
HIPAA compliance and secure data handling.

Author: AI Development Workflow Assignment
Date: 2024
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests (configure appropriately for production)

# Global variables
model = None
model_path = 'readmission_model.pkl'


def load_model():
    """
    Load the trained model from disk.
    
    In production, this should be done at startup and models should be versioned.
    """
    global model
    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            logger.info(f"Model loaded successfully from {model_path}")
            return True
        else:
            logger.error(f"Model file not found: {model_path}")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False


def validate_input(data):
    """
    Validate input data for prediction.
    
    Args:
        data (dict): Input data dictionary
        
    Returns:
        tuple: (is_valid, error_message)
    """
    required_fields = [
        'age', 'length_of_stay', 'number_of_medications', 
        'number_of_diagnoses', 'previous_admissions'
    ]
    
    # Check for required fields
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"
    
    # Validate data types and ranges
    try:
        age = float(data['age'])
        if age < 0 or age > 120:
            return False, "Age must be between 0 and 120"
        
        length_of_stay = float(data['length_of_stay'])
        if length_of_stay < 0:
            return False, "Length of stay must be non-negative"
        
        number_of_medications = float(data['number_of_medications'])
        if number_of_medications < 0:
            return False, "Number of medications must be non-negative"
        
        number_of_diagnoses = float(data['number_of_diagnoses'])
        if number_of_diagnoses < 0:
            return False, "Number of diagnoses must be non-negative"
        
        previous_admissions = float(data['previous_admissions'])
        if previous_admissions < 0:
            return False, "Previous admissions must be non-negative"
        
    except (ValueError, TypeError) as e:
        return False, f"Invalid data type: {str(e)}"
    
    return True, None


def prepare_features(data):
    """
    Prepare features for model prediction.
    
    This function should match the preprocessing pipeline used during training.
    In production, this should use the same preprocessor object saved during training.
    
    Args:
        data (dict): Input data dictionary
        
    Returns:
        pd.DataFrame: Prepared features dataframe
    """
    # Create feature dictionary
    features = {
        'age': [data.get('age', 0)],
        'length_of_stay': [data.get('length_of_stay', 0)],
        'number_of_medications': [data.get('number_of_medications', 0)],
        'number_of_diagnoses': [data.get('number_of_diagnoses', 0)],
        'previous_admissions': [data.get('previous_admissions', 0)],
        'comorbidity_index': [data.get('comorbidity_index', 0)],
    }
    
    # Add categorical features if present
    if 'gender' in data:
        features['gender'] = [data['gender']]
    if 'insurance_type' in data:
        features['insurance_type'] = [data['insurance_type']]
    if 'discharge_disposition' in data:
        features['discharge_disposition'] = [data['discharge_disposition']]
    
    # Create DataFrame
    df = pd.DataFrame(features)
    
    # Apply one-hot encoding for categorical variables (simplified - should match training pipeline)
    if 'gender' in df.columns:
        df = pd.get_dummies(df, columns=['gender'], prefix='gender', drop_first=True)
    if 'insurance_type' in df.columns:
        df = pd.get_dummies(df, columns=['insurance_type'], prefix='insurance_type', drop_first=True)
    if 'discharge_disposition' in df.columns:
        df = pd.get_dummies(df, columns=['discharge_disposition'], prefix='discharge_disposition', drop_first=True)
    
    # Note: In production, you should use the same scaler and encoder from training
    # This is a simplified version for demonstration
    
    return df


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint to verify API is running.
    
    Returns:
        JSON response with API status
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict patient readmission risk.
    
    Expected JSON input:
    {
        "age": 65,
        "length_of_stay": 5,
        "number_of_medications": 8,
        "number_of_diagnoses": 3,
        "previous_admissions": 2,
        "comorbidity_index": 0.6,
        "gender": "M",
        "insurance_type": "Medicare",
        "discharge_disposition": "Home"
    }
    
    Returns:
        JSON response with prediction and risk score
    """
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please ensure the model file exists.'
        }), 500
    
    try:
        # Get input data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate input
        is_valid, error_message = validate_input(data)
        if not is_valid:
            return jsonify({'error': error_message}), 400
        
        # Prepare features
        features_df = prepare_features(data)
        
        # Make prediction
        prediction = model.predict(features_df)[0]
        probability = model.predict_proba(features_df)[0][1]
        
        # Determine risk level
        if probability >= 0.7:
            risk_level = 'High'
        elif probability >= 0.4:
            risk_level = 'Medium'
        else:
            risk_level = 'Low'
        
        # Log prediction (in production, ensure PHI is not logged)
        logger.info(f"Prediction made: risk_level={risk_level}, probability={probability:.4f}")
        
        # Return response
        response = {
            'prediction': int(prediction),
            'readmission_probability': float(probability),
            'risk_level': risk_level,
            'recommendation': get_recommendation(risk_level),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500


def get_recommendation(risk_level):
    """
    Get recommendation based on risk level.
    
    Args:
        risk_level (str): Risk level (Low, Medium, High)
        
    Returns:
        str: Recommendation text
    """
    recommendations = {
        'High': 'Schedule follow-up appointment within 7 days. Consider home health services and medication management support.',
        'Medium': 'Schedule follow-up appointment within 14 days. Monitor patient closely.',
        'Low': 'Standard discharge protocol. Schedule routine follow-up as needed.'
    }
    return recommendations.get(risk_level, 'Standard discharge protocol.')


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict readmission risk for multiple patients (batch processing).
    
    Expected JSON input:
    {
        "patients": [
            {
                "patient_id": "P001",
                "age": 65,
                ...
            },
            {
                "patient_id": "P002",
                "age": 45,
                ...
            }
        ]
    }
    
    Returns:
        JSON response with predictions for all patients
    """
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please ensure the model file exists.'
        }), 500
    
    try:
        data = request.get_json()
        
        if not data or 'patients' not in data:
            return jsonify({'error': 'No patients data provided'}), 400
        
        patients = data['patients']
        results = []
        
        for patient in patients:
            # Validate input
            is_valid, error_message = validate_input(patient)
            if not is_valid:
                results.append({
                    'patient_id': patient.get('patient_id', 'Unknown'),
                    'error': error_message
                })
                continue
            
            # Prepare features
            features_df = prepare_features(patient)
            
            # Make prediction
            prediction = model.predict(features_df)[0]
            probability = model.predict_proba(features_df)[0][1]
            
            # Determine risk level
            if probability >= 0.7:
                risk_level = 'High'
            elif probability >= 0.4:
                risk_level = 'Medium'
            else:
                risk_level = 'Low'
            
            results.append({
                'patient_id': patient.get('patient_id', 'Unknown'),
                'prediction': int(prediction),
                'readmission_probability': float(probability),
                'risk_level': risk_level,
                'recommendation': get_recommendation(risk_level)
            })
        
        return jsonify({
            'results': results,
            'total_patients': len(patients),
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        return jsonify({
            'error': f'Batch prediction failed: {str(e)}'
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Load model at startup
    logger.info("Starting API server...")
    if load_model():
        logger.info("API server ready")
        # In production, use a production WSGI server like Gunicorn
        # and configure HTTPS, authentication, etc.
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        logger.error("Failed to load model. API server not started.")
        print("ERROR: Model file not found. Please train the model first using main.py")

