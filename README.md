# � Churn Prediction System

A machine learning web application that predicts customer churn probability using Logistic Regression.

## 🚀 Quick Start

```bash
# Navigate to project
cd /home/aditya/Documents/Aditya-Backup/churn-prediction

# Activate virtual environment & run
source .venv/bin/activate
python predict.py

# Open browser
# → http://localhost:9696
```

## 📋 Features

- **Web UI** - Beautiful, responsive prediction form with animated results
- **ML Model** - Logistic Regression (~80% accuracy)
- **Real-time Predictions** - Get churn probability instantly
- **Risk Assessment** - Color-coded indicators (🟢 Low / 🟡 Medium / 🔴 High)
- **Recommendations** - Actionable insights based on predictions

## 📁 Project Structure

```
churn-prediction/
├── predict.py              # Flask web app
├── model_C=1.0.bin        # Trained ML model
├── templates/index.html    # Web UI
├── static/style.css        # Styling
├── static/script.js        # JavaScript
└── requirements.txt        # Dependencies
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

## 🛠️ API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Web UI homepage |
| `/predict` | POST | Make prediction |
| `/api/predict` | POST | Alternative API endpoint |

### Example cURL Request

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "contract": "month-to-month",
    "tenure": 1,
    "monthlycharges": 29.85
  }'
```

## � Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5 + CSS3 + Vanilla JavaScript
- **ML Model**: Scikit-learn (Logistic Regression)
- **Feature Encoding**: DictVectorizer

## � Model Performance

- **Accuracy**: 80%+
- **AUC Score**: 0.88
- **Training**: K-fold cross-validation (5 folds)

## 🐛 Troubleshooting

**Port already in use?**
```bash
# Kill existing process on port 9696
lsof -i :9696
kill -9 <PID>
```

**Missing files?**
- Verify `templates/index.html` exists
- Check `static/style.css` and `static/script.js`
- Ensure `model_C=1.0.bin` is present

## 📚 Documentation

- **Full Guide**: See `WEB_UI_GUIDE.md`
- **Model Training**: See `train.py`
- **Visual Overview**: See `PROJECT_SUMMARY.txt`

## ✅ Status

**Production Ready** ✓

All tests passed. Ready to deploy!
