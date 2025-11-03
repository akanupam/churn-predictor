import pickle
import json
from flask import Flask, render_template, request, jsonify

model_file = 'model_C=1.0.bin'

with open(model_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

app = Flask('Churn Prediction', template_folder='templates', static_folder='static')

@app.route('/')
def home():
    """Render the home page with prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests from web form and API"""
    try:
        # Get customer data from request
        customer = request.get_json()
        
        if not customer:
            return jsonify({'error': 'No customer data provided'}), 400
        
        # Validate required fields
        required_fields = ['contract', 'tenure', 'monthlycharges']
        for field in required_fields:
            if field not in customer:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Transform and predict
        X = dv.transform([customer])
        y_pred = model.predict_proba(X)[0, 1]
        churn = y_pred >= 0.5
        
        return jsonify({
            'churn_probability': float(y_pred),
            'churn': bool(churn),
            'message': 'Prediction successful'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (alternative naming)"""
    return predict()

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9696)

