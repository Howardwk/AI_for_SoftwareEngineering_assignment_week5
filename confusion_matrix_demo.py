"""
Confusion Matrix Demonstration for Part 2 of the Assignment

This script demonstrates the confusion matrix calculation and metrics
for the hospital readmission prediction case study, as specified in Part 2.

Author: AI Development Workflow Assignment
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 8)


def calculate_metrics_from_confusion_matrix(cm):
    """
    Calculate precision, recall, specificity, and F1-score from confusion matrix.
    
    Args:
        cm (np.array): 2x2 confusion matrix
        
    Returns:
        dict: Dictionary containing all metrics
    """
    # Extract values from confusion matrix
    # Assuming format: [[TN, FP], [FN, TP]]
    TN = cm[0, 0]  # True Negatives
    FP = cm[0, 1]  # False Positives
    FN = cm[1, 0]  # False Negatives
    TP = cm[1, 1]  # True Positives
    
    # Calculate metrics
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    
    return {
        'True Positives (TP)': TP,
        'False Positives (FP)': FP,
        'False Negatives (FN)': FN,
        'True Negatives (TN)': TN,
        'Precision': precision,
        'Recall (Sensitivity)': recall,
        'Specificity': specificity,
        'F1-Score': f1_score,
        'Accuracy': accuracy
    }


def demonstrate_confusion_matrix():
    """
    Demonstrate confusion matrix calculation using the hypothetical data from Part 2.
    
    From the assignment:
    - True Positives (TP): 120 (correctly predicted readmissions)
    - False Positives (FP): 30 (predicted readmission but didn't occur)
    - False Negatives (FN): 40 (missed readmissions)
    - True Negatives (TN): 810 (correctly predicted no readmission)
    Total: 1000 test patients
    """
    print("="*80)
    print("CONFUSION MATRIX DEMONSTRATION - PART 2")
    print("="*80)
    print("\nHypothetical Data from Assignment:")
    print("Total test patients: 1000")
    print("True Positives (TP): 120")
    print("False Positives (FP): 30")
    print("False Negatives (FN): 40")
    print("True Negatives (TN): 810")
    
    # Create confusion matrix
    # Format: [[TN, FP], [FN, TP]]
    cm = np.array([
        [810, 30],   # Row 0: Actual No Readmission [TN, FP]
        [40, 120]    # Row 1: Actual Readmission [FN, TP]
    ])
    
    print("\n" + "="*80)
    print("CONFUSION MATRIX")
    print("="*80)
    print("\n                    Predicted")
    print("                 Readmit  No Readmit")
    print(f"Actual Readmit     {cm[1,1]:3d}        {cm[1,0]:3d}")
    print(f"      No Readmit    {cm[0,1]:3d}       {cm[0,0]:3d}")
    
    # Calculate metrics
    metrics = calculate_metrics_from_confusion_matrix(cm)
    
    print("\n" + "="*80)
    print("CALCULATED METRICS")
    print("="*80)
    print(f"\nTrue Positives (TP): {metrics['True Positives (TP)']}")
    print(f"False Positives (FP): {metrics['False Positives (FP)']}")
    print(f"False Negatives (FN): {metrics['False Negatives (FN)']}")
    print(f"True Negatives (TN): {metrics['True Negatives (TN)']}")
    
    print("\n" + "-"*80)
    print("Performance Metrics:")
    print("-"*80)
    print(f"Precision = TP / (TP + FP) = {metrics['True Positives (TP)']} / ({metrics['True Positives (TP)']} + {metrics['False Positives (FP)']})")
    print(f"         = {metrics['True Positives (TP)']} / {metrics['True Positives (TP)'] + metrics['False Positives (FP)']}")
    print(f"         = {metrics['Precision']:.4f} ({metrics['Precision']*100:.2f}%)")
    print(f"\nInterpretation: Of all patients predicted to be readmitted, {metrics['Precision']*100:.1f}% actually were readmitted.")
    
    print(f"\nRecall (Sensitivity) = TP / (TP + FN) = {metrics['True Positives (TP)']} / ({metrics['True Positives (TP)']} + {metrics['False Negatives (FN)']})")
    print(f"                    = {metrics['True Positives (TP)']} / {metrics['True Positives (TP)'] + metrics['False Negatives (FN)']}")
    print(f"                    = {metrics['Recall (Sensitivity)']:.4f} ({metrics['Recall (Sensitivity)']*100:.2f}%)")
    print(f"\nInterpretation: The model correctly identified {metrics['Recall (Sensitivity)']*100:.1f}% of all actual readmissions.")
    
    print(f"\nSpecificity = TN / (TN + FP) = {metrics['True Negatives (TN)']} / ({metrics['True Negatives (TN)']} + {metrics['False Positives (FP)']})")
    print(f"           = {metrics['True Negatives (TN)']} / {metrics['True Negatives (TN)'] + metrics['False Positives (FP)']}")
    print(f"           = {metrics['Specificity']:.4f} ({metrics['Specificity']*100:.2f}%)")
    print(f"\nInterpretation: The model correctly identified {metrics['Specificity']*100:.1f}% of patients who were not readmitted.")
    
    print(f"\nF1-Score = 2 × (Precision × Recall) / (Precision + Recall)")
    print(f"        = 2 × ({metrics['Precision']:.4f} × {metrics['Recall (Sensitivity)']:.4f}) / ({metrics['Precision']:.4f} + {metrics['Recall (Sensitivity)']:.4f})")
    print(f"        = 2 × {metrics['Precision'] * metrics['Recall (Sensitivity)']:.4f} / {metrics['Precision'] + metrics['Recall (Sensitivity)']:.4f}")
    print(f"        = {metrics['F1-Score']:.4f} ({metrics['F1-Score']*100:.2f}%)")
    
    print(f"\nAccuracy = (TP + TN) / (TP + TN + FP + FN)")
    print(f"        = ({metrics['True Positives (TP)']} + {metrics['True Negatives (TN)']}) / ({metrics['True Positives (TP)']} + {metrics['True Negatives (TN)']} + {metrics['False Positives (FP)']} + {metrics['False Negatives (FN)']})")
    print(f"        = {metrics['True Positives (TP)'] + metrics['True Negatives (TN)']} / {metrics['True Positives (TP)'] + metrics['True Negatives (TN)'] + metrics['False Positives (FP)'] + metrics['False Negatives (FN)']}")
    print(f"        = {metrics['Accuracy']:.4f} ({metrics['Accuracy']*100:.2f}%)")
    
    # Visualize confusion matrix
    plot_confusion_matrix(cm, save_path='confusion_matrix_demo.png')
    
    # Create summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    summary_df = pd.DataFrame({
        'Metric': ['Precision', 'Recall (Sensitivity)', 'Specificity', 'F1-Score', 'Accuracy'],
        'Value': [
            metrics['Precision'],
            metrics['Recall (Sensitivity)'],
            metrics['Specificity'],
            metrics['F1-Score'],
            metrics['Accuracy']
        ],
        'Percentage': [
            f"{metrics['Precision']*100:.2f}%",
            f"{metrics['Recall (Sensitivity)']*100:.2f}%",
            f"{metrics['Specificity']*100:.2f}%",
            f"{metrics['F1-Score']*100:.2f}%",
            f"{metrics['Accuracy']*100:.2f}%"
        ]
    })
    print(summary_df.to_string(index=False))
    
    print("\n" + "="*80)
    print("CLINICAL INTERPRETATION")
    print("="*80)
    print("\nFor the hospital readmission prediction case study:")
    print(f"• Precision ({metrics['Precision']*100:.1f}%): {metrics['Precision']*100:.1f}% of patients flagged as high-risk actually get readmitted.")
    print(f"  This helps avoid unnecessary interventions for low-risk patients.")
    print(f"\n• Recall ({metrics['Recall (Sensitivity)']*100:.1f}%): The model catches {metrics['Recall (Sensitivity)']*100:.1f}% of all readmissions.")
    print(f"  However, {metrics['False Negatives (FN)']} readmissions were missed (false negatives).")
    print(f"\n• Specificity ({metrics['Specificity']*100:.1f}%): {metrics['Specificity']*100:.1f}% of non-readmitted patients are correctly identified.")
    print(f"  This reduces false alarms and unnecessary resource allocation.")
    print(f"\n• F1-Score ({metrics['F1-Score']*100:.1f}%): Balanced measure of precision and recall.")
    print(f"  A score of {metrics['F1-Score']*100:.1f}% indicates good overall performance.")
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    print("\nBased on these metrics:")
    if metrics['Recall (Sensitivity)'] < 0.8:
        print("• Consider lowering the prediction threshold to improve recall (catch more readmissions)")
        print("  This may slightly decrease precision but is important in healthcare where missing")
        print("  a high-risk patient can have serious consequences.")
    if metrics['Precision'] < 0.75:
        print("• Consider raising the prediction threshold to improve precision (reduce false positives)")
        print("  This helps avoid unnecessary interventions and resource waste.")
    print("• Monitor these metrics continuously in production to detect concept drift.")
    print("• Use precision-recall curve to find optimal threshold based on hospital's priorities.")
    
    return metrics, cm


def plot_confusion_matrix(cm, save_path='confusion_matrix_demo.png'):
    """
    Plot and save confusion matrix visualization.
    
    Args:
        cm (np.array): Confusion matrix
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['No Readmission', 'Readmission'],
        yticklabels=['No Readmission', 'Readmission'],
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix - Patient Readmission Prediction\n(Hypothetical Data from Part 2)', 
              fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    
    # Add text annotations
    TP = cm[1, 1]
    FP = cm[0, 1]
    FN = cm[1, 0]
    TN = cm[0, 0]
    
    # Add metric annotations
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    
    textstr = f'Precision: {precision:.2%}\nRecall: {recall:.2%}'
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix visualization saved to {save_path}")
    plt.close()


if __name__ == "__main__":
    # Run demonstration
    metrics, cm = demonstrate_confusion_matrix()
    
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
    print("\nThis demonstration shows the confusion matrix calculation and metrics")
    print("for the hospital readmission prediction case study (Part 2 of the assignment).")
    print("\nThe visualization has been saved to 'confusion_matrix_demo.png'")

