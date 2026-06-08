# Song Part Classification from Chord Sequences

A machine learning project that predicts the structural part of a song (intro, verse, chorus, bridge, etc.) based on chord progressions.

This is a solo academic project built using classical machine learning models and text-based feature engineering.

---

## Project Overview

The goal of this project is to classify song sections from chord sequences using NLP-style feature extraction (TF-IDF) and machine learning models.

The system identifies the main song part from structured chord data and evaluates multiple classification models.

This project demonstrates how symbolic musical structures can be modeled using classical NLP techniques.
---

## Dataset

- Source: Chord sequence dataset (Chordonomicon format)
- Format: CSV
- Key column: `chords`
- Target: `main_part`

Note: Dataset is excluded from the repository due to size constraints.

---

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

---

## Machine Learning Models Used

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

---

## Feature Engineering

- Regex-based extraction of song parts from chord tags
- Normalization of labeled sections (verse_1 → verse)
- TF-IDF vectorization of chord sequences (1–2 grams)

---

## Project Structure

ml_project/
├── assets/               # Visualizations and plots
├── data/                 # Dataset (excluded via .gitignore)
├── models/               # Saved trained models (.joblib)
├── notebooks/            # Jupyter notebook (main workflow)
├── reports/              # Final report PDF
├── src/                  # Modular source code
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── model_utils.py
├── requirements.txt
├── README.md
└── .gitignore

---

## Model Performance

| Model                | Description |
|---------------------|-------------|
| Logistic Regression | Baseline linear model |
| SVM                 | Non-linear classifier |
| Random Forest       | Ensemble-based model |

Final model is selected based on highest validation accuracy.

---

## How to Run

### 1. Clone repository

```bash
git clone https://github.com/RjungThapa/ml_project.git  
cd ml_project  
```

---

### 2. Create virtual environment

```bash
python -m venv venv  
source venv/bin/activate   # Linux/Mac  
venv\Scripts\activate      # Windows  
```
---

### 3. Install dependencies
```bash
pip install -r requirements.txt  
```
---

### 4. Run notebook
```bash
jupyter notebook notebooks/main_notebook.ipynb  
```
---

## Outputs

- Confusion matrices for all models
- Accuracy comparison chart
- Final trained model saved as `.joblib`
- Label encoder saved for inference

---

## Future Improvements

- Deploy model as REST API (Flask/FastAPI)
- Improve feature engineering using deep learning embeddings
- Add real-time chord input prediction system
- Expand dataset for better generalization

---

## Author

Rhythm Jung Thapa  
Academic Project – Artificial Intelligence & Machine Learning  

---

## License

This project is for academic purposes only.
