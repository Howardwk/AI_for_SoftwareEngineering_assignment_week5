# Understanding the AI Development Workflow
## Assignment Submission

**Course:** AI for Software Engineering  
**Duration:** 7 days  
**Total Points:** 100

---

## Table of Contents

1. [Part 1: Short Answer Questions (30 points)](#part-1-short-answer-questions)
2. [Part 2: Case Study Application (40 points)](#part-2-case-study-application)
3. [Part 3: Critical Thinking (20 points)](#part-3-critical-thinking)
4. [Part 4: Reflection & Workflow Diagram (10 points)](#part-4-reflection--workflow-diagram)
5. [References](#references)

---

## Part 1: Short Answer Questions (30 points)

### 1. Problem Definition (6 points)

**Hypothetical AI Problem:** Predicting Student Dropout Rates

**Three Objectives:**
1. **Early Identification:** Identify at-risk students early in their academic journey (within the first semester) to enable timely intervention.
2. **Resource Optimization:** Allocate counseling and support resources efficiently by prioritizing students with the highest dropout risk.
3. **Intervention Effectiveness:** Measure and improve the effectiveness of intervention programs by tracking predicted vs. actual outcomes.

**Two Stakeholders:**
1. **Academic Administrators:** University deans, department heads, and student affairs officers who need data-driven insights to make policy decisions and allocate resources.
2. **Students:** Current and prospective students who benefit from personalized support and early intervention programs that improve retention rates.

**Key Performance Indicator (KPI):**
- **Early Intervention Success Rate:** Percentage of students identified as high-risk who successfully complete their program after receiving targeted interventions. Target: ≥70% of high-risk students (predicted dropout probability >0.6) should complete their program within the standard duration after intervention.

---

### 2. Data Collection & Preprocessing (8 points)

**Two Data Sources:**
1. **Student Information System (SIS):** Contains academic records (GPA, course grades, enrollment history, attendance), demographic information (age, gender, socioeconomic status), and enrollment patterns (full-time/part-time status, course load).
2. **Learning Management System (LMS):** Provides behavioral data including login frequency, assignment submission timeliness, participation in online discussions, time spent on course materials, and engagement metrics.

**Potential Bias in the Data:**
- **Socioeconomic Bias:** Students from lower socioeconomic backgrounds may have limited access to technology, stable internet, or quiet study spaces, leading to lower LMS engagement scores. This could cause the model to incorrectly associate low engagement with dropout risk when the real issue is resource inequality, potentially reinforcing existing disparities.

**Three Preprocessing Steps:**
1. **Handling Missing Data:**
   - For categorical features (e.g., major, enrollment type), use mode imputation or create a "Unknown" category.
   - For numerical features (e.g., GPA, attendance), use median imputation to avoid outlier influence, or use forward-fill for time-series data.
   - If >30% of data is missing for a feature, consider dropping it or using domain knowledge to determine if missingness is informative (e.g., missing financial aid data might indicate higher socioeconomic status).

2. **Normalization/Standardization:**
   - Apply StandardScaler (z-score normalization) to numerical features with different scales (e.g., GPA: 0-4.0, attendance: 0-100, login frequency: 0-500) to ensure all features contribute equally to the model.
   - This is particularly important for distance-based algorithms (e.g., KNN) and gradient-based optimization (e.g., neural networks).

3. **Feature Engineering:**
   - Create temporal features: "semesters_completed", "GPA_trend" (slope of GPA over time), "attendance_decline_rate".
   - Encode categorical variables: Use one-hot encoding for nominal variables (e.g., major) and ordinal encoding for ordinal variables (e.g., year level: Freshman=1, Sophomore=2, etc.).
   - Create interaction features: "GPA × attendance" to capture students with both low GPA and poor attendance, which may be a stronger predictor than either alone.

---

### 3. Model Development (8 points)

**Model Choice: Gradient Boosting (XGBoost)**
- **Justification:** 
  - Handles mixed data types (numerical and categorical) effectively.
  - Provides feature importance scores, aiding interpretability for stakeholders.
  - Robust to outliers and missing values.
  - High predictive performance on tabular data, which is common in student dropout prediction.
  - Faster training than deep learning models and requires less data preprocessing.

**Data Splitting Strategy:**
- **Training Set (70%):** Used to train the model and learn patterns.
- **Validation Set (15%):** Used for hyperparameter tuning and model selection during development.
- **Test Set (15%):** Held out completely until final evaluation to provide an unbiased estimate of model performance on unseen data.
- **Stratified Splitting:** Ensure each split maintains the same proportion of dropout cases (e.g., if 20% of students drop out, each split should have ~20% dropout cases) to prevent class imbalance issues.

**Two Hyperparameters to Tune:**
1. **Learning Rate (eta):** Controls the step size during optimization. Lower values (0.01-0.1) make the model learn more slowly but can lead to better generalization. Higher values (0.3-0.5) train faster but risk overfitting. Tune using grid search or random search on the validation set.
2. **Max Depth:** Controls the complexity of individual trees. Lower values (3-6) create simpler models that generalize better but may underfit. Higher values (8-12) capture more complex patterns but risk overfitting. Balance between model complexity and generalization.

---

### 4. Evaluation & Deployment (8 points)

**Two Evaluation Metrics:**
1. **Precision-Recall Curve (PR-AUC):** 
   - **Relevance:** In dropout prediction, we typically have imbalanced classes (fewer dropouts than completions). PR-AUC focuses on the performance of the positive class (dropouts) and is more informative than ROC-AUC when classes are imbalanced. It helps identify the optimal threshold for intervention allocation.

2. **F1-Score:**
   - **Relevance:** Balances precision (minimizing false positives to avoid wasting resources on low-risk students) and recall (minimizing false negatives to ensure we catch all at-risk students). The harmonic mean ensures both metrics are considered, which is crucial when intervention resources are limited.

**Concept Drift:**
- **Definition:** Concept drift occurs when the statistical properties of the target variable (dropout patterns) change over time, making the model's predictions less accurate. For example, changes in admission policies, economic conditions, or curriculum structure could alter dropout patterns.

**Monitoring Post-Deployment:**
- **Performance Monitoring:** Track model accuracy, precision, and recall on a monthly basis. If performance drops below a threshold (e.g., F1-score < 0.7), trigger a retraining pipeline.
- **Data Distribution Monitoring:** Compare feature distributions between training data and incoming data using statistical tests (e.g., Kolmogorov-Smirnov test) or drift detection algorithms (e.g., ADWIN, Page-Hinkley test).
- **Prediction Monitoring:** Track prediction distributions over time. Sudden shifts in predicted dropout probabilities may indicate concept drift.
- **Feedback Loop:** Collect actual outcomes (did students drop out?) and compare with predictions to calculate real-world performance metrics.

**Technical Challenge During Deployment:**
- **Scalability:** As the student population grows or the model is deployed across multiple campuses, the system must handle increased prediction requests. Solutions include:
  - **Model Serving:** Use containerization (Docker) and orchestration (Kubernetes) to scale model inference horizontally.
  - **Batch Processing:** For non-real-time predictions, process predictions in batches during off-peak hours.
  - **Caching:** Cache predictions for students whose data hasn't changed since the last prediction.
  - **Model Optimization:** Use model compression techniques (quantization, pruning) or deploy lighter models (e.g., logistic regression) for initial screening, reserving complex models for high-stakes decisions.

---

## Part 2: Case Study Application (40 points)

### Scenario: Hospital Patient Readmission Risk Prediction

A hospital wants an AI system to predict patient readmission risk within 30 days of discharge.

---

### Problem Scope (5 points)

**Problem Definition:**
Develop a machine learning model to predict the probability that a patient will be readmitted to the hospital within 30 days of discharge, enabling healthcare providers to implement targeted post-discharge interventions and reduce readmission rates.

**Objectives:**
1. **Reduce Readmission Rates:** Lower the 30-day readmission rate by identifying high-risk patients before discharge.
2. **Improve Patient Outcomes:** Enable timely interventions (e.g., follow-up appointments, medication management, home health services) for at-risk patients.
3. **Cost Optimization:** Reduce healthcare costs associated with preventable readmissions while maintaining quality of care.

**Stakeholders:**
1. **Healthcare Providers:** Doctors, nurses, and care coordinators who use predictions to make discharge planning decisions.
2. **Hospital Administrators:** Executives and quality improvement teams who track readmission metrics and allocate resources.
3. **Patients:** Individuals whose health outcomes and care experience are directly impacted by the quality of post-discharge care.
4. **Insurance Companies/Payers:** Entities that bear the cost of readmissions and have financial incentives to reduce them.

---

### Data Strategy (10 points)

**Proposed Data Sources:**
1. **Electronic Health Records (EHRs):** 
   - Clinical data: diagnoses (ICD-10 codes), procedures, lab results, vital signs, medication history, length of stay.
   - Provider notes: discharge summaries, progress notes (using NLP for extraction).

2. **Demographics:**
   - Age, gender, race/ethnicity, insurance type, zip code (for socioeconomic indicators).

3. **Administrative Data:**
   - Previous admission history, emergency department visits, number of medications, discharge disposition (home, skilled nursing facility, etc.).

4. **Social Determinants of Health:**
   - Housing status, social support availability, transportation access (if available through social work assessments).

**Two Ethical Concerns:**
1. **Patient Privacy (HIPAA Compliance):**
   - **Concern:** EHR data contains highly sensitive Protected Health Information (PHI). Unauthorized access or data breaches could violate patient privacy and result in legal penalties.
   - **Mitigation:** Implement strict access controls, data encryption (at rest and in transit), audit logs, and de-identification techniques (e.g., removing direct identifiers, using synthetic data for development). Ensure all staff are trained on HIPAA regulations.

2. **Algorithmic Bias and Health Disparities:**
   - **Concern:** If training data reflects existing healthcare disparities (e.g., certain demographic groups receive less care or have worse outcomes due to systemic issues), the model may perpetuate or amplify these biases, leading to unequal care recommendations.
   - **Mitigation:** Conduct bias audits across demographic groups, use fairness metrics (e.g., equalized odds, demographic parity), and consider using race-aware models or removing race as a direct feature while accounting for its effects through proxy variables. Regularly monitor model performance across subgroups.

**Preprocessing Pipeline:**
1. **Data Extraction:**
   - Extract structured data from EHRs (SQL queries).
   - Use NLP (e.g., spaCy, clinicalBERT) to extract information from unstructured notes (e.g., social support, medication adherence concerns).

2. **Handling Missing Data:**
   - Clinical variables: Use forward-fill for time-series data (e.g., lab values), median imputation for numerical features, mode for categorical.
   - If >40% missing, consider dropping the feature or creating a "missing" indicator variable.

3. **Feature Engineering:**
   - **Temporal Features:** "days_since_last_admission", "number_of_admissions_past_year", "length_of_stay".
   - **Clinical Features:** "number_of_diagnoses", "number_of_procedures", "number_of_medications", "comorbidity_index" (e.g., Charlson Comorbidity Index).
   - **Categorical Encoding:** One-hot encode diagnosis categories, ordinal encode severity scores.
   - **Interaction Features:** "age × comorbidity_index", "number_of_medications × length_of_stay".

4. **Normalization:**
   - StandardScaler for numerical features (age, lab values, vital signs).

5. **Target Variable Creation:**
   - Binary classification: 1 if readmitted within 30 days, 0 otherwise.
   - Exclude patients who died or were transferred to another facility.

---

### Model Development (10 points)

**Model Selection: Random Forest Classifier**
- **Justification:**
  - Handles mixed data types and missing values well.
  - Provides feature importance for interpretability (critical in healthcare).
  - Robust to outliers and non-linear relationships.
  - Less prone to overfitting than single decision trees.
  - Fast training and prediction, suitable for real-time deployment.

**Confusion Matrix (Hypothetical Data):**

Assume we have 1000 test patients:
- True Positives (TP): 120 (correctly predicted readmissions)
- False Positives (FP): 30 (predicted readmission but didn't occur)
- False Negatives (FN): 40 (missed readmissions)
- True Negatives (TN): 810 (correctly predicted no readmission)

**Confusion Matrix:**
```
                    Predicted
                 Readmit  No Readmit
Actual Readmit     120       40
      No Readmit    30      810
```

**Calculations:**
- **Precision = TP / (TP + FP) = 120 / (120 + 30) = 120 / 150 = 0.80 (80%)**
  - Interpretation: Of all patients predicted to be readmitted, 80% actually were readmitted.

- **Recall (Sensitivity) = TP / (TP + FN) = 120 / (120 + 40) = 120 / 160 = 0.75 (75%)**
  - Interpretation: The model correctly identified 75% of all actual readmissions.

- **Specificity = TN / (TN + FP) = 810 / (810 + 30) = 810 / 840 = 0.964 (96.4%)**
  - Interpretation: The model correctly identified 96.4% of patients who were not readmitted.

- **F1-Score = 2 × (Precision × Recall) / (Precision + Recall) = 2 × (0.80 × 0.75) / (0.80 + 0.75) = 1.2 / 1.55 = 0.774 (77.4%)**

---

### Deployment (10 points)

**Steps to Integrate Model into Hospital System:**
1. **API Development:**
   - Create a REST API (e.g., using Flask or FastAPI) that accepts patient data and returns readmission risk scores.
   - Endpoint: `POST /api/predict-readmission` with patient features as input.

2. **Model Serving:**
   - Deploy model using containerization (Docker) for consistency across environments.
   - Use a model serving framework (e.g., MLflow, TensorFlow Serving) for versioning and A/B testing.

3. **Integration with EHR:**
   - Connect API to EHR system via HL7 FHIR (Fast Healthcare Interoperability Resources) standards.
   - Trigger predictions automatically when a discharge order is placed.

4. **User Interface:**
   - Display risk scores in the EHR dashboard with color-coded alerts (red: high risk, yellow: medium risk, green: low risk).
   - Provide feature importance explanations to help clinicians understand predictions.

5. **Monitoring & Logging:**
   - Implement logging for all predictions and outcomes.
   - Set up alerts for model performance degradation or system failures.

**HIPAA Compliance:**
1. **Access Controls:**
   - Implement role-based access control (RBAC). Only authorized healthcare providers can access predictions.
   - Use authentication (e.g., OAuth 2.0) and audit logs for all data access.

2. **Data Encryption:**
   - Encrypt data in transit (TLS 1.3) and at rest (AES-256).
   - Use secure communication channels between systems.

3. **De-identification:**
   - Minimize PHI exposure by only transmitting necessary features for prediction.
   - Use tokenization or hashing for patient identifiers in logs.

4. **Business Associate Agreements (BAAs):**
   - Ensure all third-party vendors (cloud providers, API hosting services) sign BAAs.

5. **Regular Audits:**
   - Conduct periodic security audits and penetration testing.
   - Maintain documentation of all data handling procedures.

---

### Optimization (5 points)

**Method to Address Overfitting:**
- **Cross-Validation with Early Stopping:**
  - Use k-fold cross-validation (k=5) during training to assess model performance on multiple validation sets.
  - Implement early stopping: monitor validation loss during training and stop when it stops improving (prevents the model from learning noise).
  - Additionally, use regularization techniques:
    - **Random Forest:** Limit `max_depth` (e.g., max_depth=10), increase `min_samples_split` (e.g., min_samples_split=20), and reduce `max_features` (e.g., sqrt of total features).
    - **Feature Selection:** Use feature importance scores to remove low-importance features that may contribute to overfitting.
    - **Ensemble Pruning:** Reduce the number of trees in the forest if adding more trees doesn't improve validation performance.

---

## Part 3: Critical Thinking (20 points)

### Ethics & Bias (10 points)

**How Biased Training Data Might Affect Patient Outcomes:**
- **Disparate Impact:** If training data underrepresents certain demographic groups (e.g., racial minorities, rural patients) or reflects historical biases in care delivery, the model may:
  - **Underestimate risk** for underrepresented groups, leading to fewer interventions and higher actual readmission rates.
  - **Overestimate risk** for overrepresented groups, potentially leading to unnecessary interventions or "labeling" effects that affect care quality.
  - **Perpetuate Health Disparities:** Biased models can reinforce existing inequalities, as patients from marginalized groups may receive less effective care recommendations.

- **Real-World Example:** If the training data shows that patients from low-income neighborhoods have higher readmission rates due to lack of access to follow-up care (not due to clinical factors), the model might incorrectly attribute this to patient characteristics rather than systemic barriers, leading to unfair risk assessments.

**Strategy to Mitigate Bias:**
- **Fairness-Aware Machine Learning:**
  - **Pre-processing:** Ensure balanced representation across demographic groups in training data. Use techniques like SMOTE (Synthetic Minority Oversampling Technique) or stratified sampling.
  - **In-processing:** Use fairness constraints during model training. For example, optimize for equalized odds (ensuring similar true positive and false positive rates across groups) or demographic parity.
  - **Post-processing:** Adjust prediction thresholds for different demographic groups to achieve fairness, though this must be done carefully to avoid reverse discrimination.
  - **Regular Auditing:** Continuously monitor model performance metrics (precision, recall, F1) across demographic subgroups and retrain if disparities are detected.
  - **Interpretability:** Use SHAP (SHapley Additive exPlanations) values to understand which features drive predictions for different groups and identify potential bias sources.

---

### Trade-offs (10 points)

**Trade-off Between Model Interpretability and Accuracy in Healthcare:**
- **Interpretability is Critical:** In healthcare, clinicians need to understand why a model made a prediction to:
  - Build trust and acceptance.
  - Identify potential errors or biases.
  - Make informed decisions that align with clinical judgment.
  - Meet regulatory requirements (e.g., FDA requires explainability for medical AI).

- **Accuracy is Also Critical:** Higher accuracy can save lives and reduce costs. Complex models (e.g., deep neural networks, gradient boosting) often achieve better performance but are "black boxes."

- **Balancing Act:**
  - **Option 1:** Use interpretable models (e.g., logistic regression, decision trees) with slightly lower accuracy but full transparency.
  - **Option 2:** Use complex models (e.g., XGBoost, neural networks) but add interpretability layers:
    - **SHAP values:** Explain individual predictions.
    - **LIME (Local Interpretable Model-agnostic Explanations):** Provide local explanations.
    - **Feature importance:** Show which factors contribute most to predictions.
  - **Option 3:** Hybrid approach—use a complex model for initial screening, then an interpretable model for high-risk cases to provide detailed explanations.

- **Recommendation:** In healthcare, prioritize interpretability with acceptable accuracy (e.g., F1-score >0.75) over maximum accuracy with low interpretability, as clinician trust and regulatory compliance are paramount.

**Impact of Limited Computational Resources on Model Choice:**
- **Constraints:** Limited CPU, memory, or cloud budget may restrict model complexity and training time.

- **Model Selection Adjustments:**
  1. **Simpler Models:** Choose logistic regression or shallow decision trees over deep neural networks or large ensemble methods. These train faster and require less memory.
  2. **Feature Reduction:** Use feature selection (e.g., mutual information, chi-square tests) to reduce dimensionality before training, decreasing computational requirements.
  3. **Efficient Algorithms:** Use scikit-learn's `SGDClassifier` (stochastic gradient descent) for large datasets instead of batch training, or use approximate methods (e.g., approximate nearest neighbors).
  4. **Model Compression:** If a complex model is necessary, use techniques like:
     - **Pruning:** Remove less important features or model components.
     - **Quantization:** Reduce precision of model parameters (e.g., float32 to float16).
     - **Knowledge Distillation:** Train a smaller "student" model to mimic a larger "teacher" model.

- **Practical Example:** Instead of training a 1000-tree Random Forest, train a 100-tree forest with limited depth (max_depth=5) and use feature selection to reduce input features from 200 to 50. This reduces training time from hours to minutes while maintaining reasonable performance.

---

## Part 4: Reflection & Workflow Diagram (10 points)

### Reflection (5 points)

**Most Challenging Part of the Workflow:**
- **Data Preprocessing and Feature Engineering** was the most challenging aspect. This stage requires deep domain knowledge to:
  - Identify which features are clinically relevant and which are noise.
  - Handle missing data appropriately (missingness can be informative in healthcare—e.g., missing lab values might indicate a patient didn't need that test).
  - Create meaningful features from raw data (e.g., calculating comorbidity indices, temporal patterns).
  - Balance between including enough information for accurate predictions and avoiding overfitting from too many features.

- **Why it was challenging:** Unlike model training (which can be automated to some extent), preprocessing requires iterative experimentation, domain expertise, and careful consideration of data quality issues that are unique to healthcare (e.g., irregular sampling, clinical coding variations, data entry errors).

**Improvements with More Time/Resources:**
1. **Enhanced Data Collection:**
   - Integrate more data sources (e.g., wearable device data, social determinants of health from community databases).
   - Collect longitudinal data over multiple years to capture long-term patterns.

2. **Advanced Feature Engineering:**
   - Use deep learning for automatic feature extraction from unstructured text (clinical notes) using transformer models (e.g., clinicalBERT).
   - Implement time-series analysis to capture temporal patterns in patient vitals and lab values.

3. **Model Ensemble:**
   - Combine multiple models (e.g., Random Forest + Neural Network + Logistic Regression) using stacking or voting to improve robustness.

4. **Comprehensive Evaluation:**
   - Conduct extensive A/B testing in a controlled clinical setting before full deployment.
   - Perform subgroup analysis across diverse patient populations to ensure fairness.

5. **Continuous Learning:**
   - Implement an online learning system that updates the model as new data arrives, adapting to concept drift automatically.

---

### Workflow Diagram (5 points)

**AI Development Workflow Flowchart:**

```
┌─────────────────────────────────────────────────────────────────┐
│                    AI DEVELOPMENT WORKFLOW                       │
└─────────────────────────────────────────────────────────────────┘

1. PROBLEM DEFINITION
   ├─ Define objectives and success criteria
   ├─ Identify stakeholders and requirements
   └─ Establish KPIs and evaluation metrics
        │
        ▼
2. DATA COLLECTION
   ├─ Identify data sources
   ├─ Gather raw data
   ├─ Assess data quality and availability
   └─ Address privacy and ethical concerns
        │
        ▼
3. DATA PREPROCESSING
   ├─ Data cleaning (handle missing values, outliers)
   ├─ Feature engineering
   ├─ Data transformation (normalization, encoding)
   └─ Data validation
        │
        ▼
4. EXPLORATORY DATA ANALYSIS (EDA)
   ├─ Statistical summaries
   ├─ Visualizations
   ├─ Identify patterns and correlations
   └─ Detect biases and data issues
        │
        ▼
5. DATA SPLITTING
   ├─ Training set (70%)
   ├─ Validation set (15%)
   └─ Test set (15%)
        │
        ▼
6. MODEL SELECTION
   ├─ Choose algorithm(s) based on problem type
   ├─ Consider interpretability vs. accuracy trade-offs
   └─ Justify model choice
        │
        ▼
7. MODEL TRAINING
   ├─ Train on training set
   ├─ Hyperparameter tuning (using validation set)
   └─ Cross-validation
        │
        ▼
8. MODEL EVALUATION
   ├─ Evaluate on test set
   ├─ Calculate metrics (accuracy, precision, recall, F1, etc.)
   ├─ Confusion matrix analysis
   └─ Performance visualization
        │
        ▼
9. MODEL OPTIMIZATION
   ├─ Address overfitting/underfitting
   ├─ Feature selection
   ├─ Model refinement
   └─ Iterate if performance is unsatisfactory
        │
        ▼
10. MODEL VALIDATION
    ├─ Validate on hold-out data
    ├─ Bias and fairness auditing
    ├─ Interpretability analysis
    └─ Clinical/domain expert review
        │
        ▼
11. DEPLOYMENT PREPARATION
    ├─ Model serialization
    ├─ API development
    ├─ Integration with existing systems
    └─ Compliance checks (HIPAA, regulations)
        │
        ▼
12. DEPLOYMENT
    ├─ Deploy to production environment
    ├─ A/B testing (if applicable)
    ├─ User training and documentation
    └─ Monitoring setup
        │
        ▼
13. MONITORING & MAINTENANCE
    ├─ Performance monitoring
    ├─ Concept drift detection
    ├─ Collect feedback and outcomes
    └─ Model retraining pipeline
        │
        ▼
14. ITERATION
    └─ Return to earlier stages as needed
         (continuous improvement cycle)
```

**Key Stages Summary:**
1. **Problem Definition** → Understand the problem and requirements
2. **Data Collection** → Gather relevant data
3. **Data Preprocessing** → Clean and prepare data
4. **EDA** → Explore and understand data
5. **Data Splitting** → Divide data for training/validation/testing
6. **Model Selection** → Choose appropriate algorithm
7. **Model Training** → Train and tune the model
8. **Model Evaluation** → Assess performance
9. **Model Optimization** → Improve model performance
10. **Model Validation** → Validate with experts and stakeholders
11. **Deployment Preparation** → Prepare for production
12. **Deployment** → Launch in production
13. **Monitoring & Maintenance** → Monitor and maintain the system
14. **Iteration** → Continuously improve

---

## References

1. Provost, F., & Fawcett, T. (2013). *Data Science for Business: What You Need to Know about Data Mining and Data-Analytic Thinking*. O'Reilly Media.

2. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow: Concepts, Tools, and Techniques to Build Intelligent Systems* (2nd ed.). O'Reilly Media.

3. Rajkomar, A., Dean, J., & Kohane, I. (2019). Machine Learning in Medicine. *New England Journal of Medicine*, 380(14), 1347-1358.

4. Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, 366(6464), 447-453.

5. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

6. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30.

7. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 1-37.

8. Health Insurance Portability and Accountability Act (HIPAA). (1996). Public Law 104-191.

9. Caruana, R., Lou, Y., Gehrke, J., Koch, P., Sturm, M., & Elhadad, N. (2015). Intelligible models for healthcare: Predicting pneumonia risk and hospital 30-day readmission. *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1721-1730.

10. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

---

**End of Assignment**

