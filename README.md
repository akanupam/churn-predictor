#  Churn Prediction System

A machine learning web application that predicts customer churn probability using Logistic Regression.

# 🚀 Quick Start

## Create and activate virtual environment & run
python3 -m venv venv (for windows just use 'python' not 'python3')<br>
source .venv/bin/activate <br>
pip install -r requirements.txt<br>
python predict.py

## Open browser
 → http://localhost:9696
```

## 📋 Features

- **Web UI** - Beautiful, responsive prediction form with animated results
- **ML Model** - Logistic Regression (~80% accuracy)
- **Real-time Predictions** - Get churn probability instantly
- **Risk Assessment** - Color-coded indicators (🟢 Low / 🟡 Medium / 🔴 High)
- **Recommendations** - Actionable insights based on predictions

```

## 🎯 Input Fields

1. **Contract Type** - Month-to-Month / One Year / Two Year
2. **Tenure** - Customer months (0-72)
3. **Monthly Charges** - Service cost in dollars

## 📊 Output

```json
{
  "churn_probability": 0.61,
  "churn": true,
  "risk_level": "High"
}
```

##  Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5 + CSS3 + Vanilla JavaScript
- **ML Model**: Scikit-learn (Logistic Regression)
- **Feature Encoding**: DictVectorizer

## � Model Performance

- **Accuracy**: 80%+
- **AUC Score**: 0.88
- **Training**: K-fold cross-validation (5 folds)


