
import json
import pickle

# First, test that we can load the model independently
model_file = 'model_C=1.0.bin'

with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

print("✓ Model loaded successfully\n")

# Now test the Flask app by simulating what predict.py does
from flask import Flask, request
from urllib import request as urllib_request

app = Flask('Churn Prediction')

@app.route('/predict', methods=['POST'])
def predict():
    customer = request.json
    X = dv.transform([customer])
    y_pred = model.predict_proba(X)[0, 1]
    churn = y_pred >= 0.5
    return {'churn_probability': float(y_pred), 'churn': bool(churn)}


# Create test client
client = app.test_client()


customer1 = {
    'contract': 'month-to-month',
    'tenure': 1,
    'monthlycharges': 29.85,
}


print(f"Input: {customer1}")
response = client.post(
    '/predict',
    data=json.dumps(customer1),
    content_type='application/json'
)
result = json.loads(response.data)
print(f"Churn Probability: {result['churn_probability']:.2%}")
print(f"Will Churn: {'Yes' if result['churn'] else 'No'}\n")



print("✓ Flask API is working correctly!")
