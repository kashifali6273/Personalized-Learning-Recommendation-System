# Personalized Learning Recommendation System

## 📌 Project Overview

This project builds a **Personalized Learning Recommendation System** that helps recommend study resources to students based on their learning style, performance, and study journey.

We use a mix of:

- **Supervised Learning** → to predict student performance.  
- **Unsupervised Learning (Clustering)** → to group students into learning styles.  
- **Reinforcement Learning (Q-learning)** → to recommend study paths and materials over time.  

The goal is to show how different AI methods can be combined for education-related applications.

---

## 🚀 Features

- Student Performance Prediction (Supervised ML)  
- Learning Style Clustering (K-means)  
- Adaptive Recommendations with Reinforcement Learning (Q-learning)  
- Per-Student Visualization → track an example student’s journey and recommendations  
- End-to-End Notebook Demo for easy walkthrough  
- Saved Models for re-use without retraining  

---

## 🛠️ Project Structure

```
Personalized_RS/
│
├── notebooks/              # Jupyter notebooks for demo & experiments
│   ├── 01_eda.ipynb
│   ├── 02_supervised_pipeline.ipynb
│   ├── 03_unsupervised.ipynb
│   ├── 04_RL.ipynb   # Reinforecement notebook
│   ├── 05_RL_Analysis.ipynb   # RL Analysis notebook
│   ├── demo.ipynb   # Full Demo notebook
│   ├── main_notebook.ipynb   
│   └── models/              # Saved models (.joblib, .pkl)
│
├── scripts/                # Python scripts for modular code
│   ├── supervised_model.py
│   ├── clustering.py
│   └── rl_policy.py
│
├── data/                   # Dataset (student performance + features)
│
├── README.md               # Project README
└── report.pdf              # Short research-style project report
```

---

## 📊 Workflow

1. **Data Preprocessing**
   - Merge student performance data and learning features.  
   - Prepare datasets for ML models.  

2. **Supervised Model (Prediction)**
   - Train ML model (Random Forest, Logistic Regression, etc.).  
   - Save best model (`best_supervised_model.joblib`).  

3. **Clustering (Unsupervised)**
   - Use K-means to group students into learning styles.  
   - Understand skills/weakness patterns.  

4. **Reinforcement Learning**
   - Apply Q-learning for adaptive recommendations.  
   - Simulate how students improve with guided study paths.  

5. **Visualization & Demo**
   - Show example student journey.  
   - Compare predicted vs actual performance.  
   - Display recommended next steps.  

---

## 📦 Installation

Clone this repo:

```bash
git clone https://github.com/yourusername/Personalized_RS.git
cd Personalized_RS
```

Create a virtual environment and install requirements:

```bash
python -m venv .venv
.venv\Scripts\activate   # on Windows
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the demo notebook:

```bash
notebooks/04_rl_policy_demo.ipynb
```

This shows the full pipeline (**supervised → clustering → reinforcement learning → visualization**).  

Load pre-trained models (no need to retrain every time):

- Supervised model: `notebooks/models/best_supervised_model.joblib`  
- RL policy: `models/rl_policy.pkl`  

Explore results and try your own experiments.

---

## 📈 Results

- The system predicts student performance with supervised ML.  
- Clusters reveal different learning styles.  
- Q-learning policy provides step-by-step recommendations for students.  
- Visualizations show student journey and recommended study path.  

---

## 📄 Report

A short research-style report (**2–3 pages**) is included as `Project_Report.pdf`, summarizing:

- Problem motivation  
- Methods used  
- Results and findings  
- Future work  

---

## 🔮 Future Work

- Test with real student datasets.  
- Add deep learning models (e.g., LSTMs for sequence learning).  
- Build a web app with Streamlit for interactive recommendations.  

---

## 🤝 Contribution

This is a **learning + portfolio project**. Suggestions and improvements are welcome!
