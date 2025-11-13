# Setup Instructions for AI Development Workflow Assignment

## Quick Setup Guide

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Complete Workflow

```bash
python main.py
```

This will:
- Generate sample data
- Preprocess the data
- Train the model
- Evaluate the model
- Generate visualizations
- Save the model

### 3. Run Individual Components

#### Data Preprocessing
```bash
python data_preprocessing.py
```

#### Model Development
```bash
python model_development.py
```

#### Confusion Matrix Demo (Part 2)
```bash
python confusion_matrix_demo.py
```

#### API Deployment
```bash
python api_deployment.py
```

Then test the API:
```bash
# Health check
curl http://localhost:5000/health

# Single prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65,
    "length_of_stay": 5,
    "number_of_medications": 8,
    "number_of_diagnoses": 3,
    "previous_admissions": 2,
    "comorbidity_index": 0.6
  }'
```

## Generating PDF from Markdown

To convert the markdown assignment document to PDF, you can use:

### Option 1: Using Pandoc (Recommended)
```bash
# Install pandoc: https://pandoc.org/installing.html
pandoc AI_Development_Workflow_Assignment.md -o AI_Development_Workflow_Assignment.pdf --pdf-engine=xelatex
```

### Option 2: Using Online Tools
- Use online markdown to PDF converters
- Or use VS Code with Markdown PDF extension

### Option 3: Using Python (markdown2pdf)
```bash
pip install markdown2pdf
# Then use a markdown to PDF converter library
```

## Project Structure

```
assignment/
├── AI_Development_Workflow_Assignment.md  # Main assignment document
├── README.md                               # Project README
├── requirements.txt                        # Dependencies
├── .gitignore                             # Git ignore rules
│
├── data_preprocessing.py                  # Data preprocessing pipeline
├── model_development.py                   # Model training and evaluation
├── main.py                                # Complete workflow script
├── api_deployment.py                      # Flask API for deployment
├── confusion_matrix_demo.py               # Part 2 demonstration
│
└── outputs/                               # Generated files (created at runtime)
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── feature_importance.png
    ├── confusion_matrix_demo.png
    └── readmission_model.pkl
```

## Submission Checklist

- [ ] Complete assignment document (AI_Development_Workflow_Assignment.md)
- [ ] All code files with proper comments
- [ ] README.md with project documentation
- [ ] requirements.txt with all dependencies
- [ ] GitHub repository with all code
- [ ] PDF version of assignment (5-10 pages)
- [ ] Share PDF as article in PLP Academy Community

## Notes

- The code uses sample data for demonstration. In production, replace with actual EHR data.
- Ensure HIPAA compliance when working with real patient data.
- All code is well-commented and follows best practices.
- The assignment document contains all answers to Parts 1-4.

## Troubleshooting

### Issue: Module not found
**Solution:** Ensure all dependencies are installed: `pip install -r requirements.txt`

### Issue: Model file not found
**Solution:** Run `python main.py` first to train and save the model.

### Issue: Port already in use (API)
**Solution:** Change the port in `api_deployment.py` or stop the process using port 5000.

### Issue: Missing visualizations
**Solution:** Ensure matplotlib and seaborn are installed: `pip install matplotlib seaborn`

