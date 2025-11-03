/* ===========================
   Churn Prediction System JS
   =========================== */

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultsSection = document.getElementById('resultsSection');
    const tenureInput = document.getElementById('tenure');
    const monthlyChargesInput = document.getElementById('monthlycharges');
    const totalChargesInput = document.getElementById('totalcharges');

    // Auto-calculate total charges
    function updateTotalCharges() {
        const tenure = parseFloat(tenureInput.value) || 0;
        const monthly = parseFloat(monthlyChargesInput.value) || 0;
        if (!totalChargesInput.value) {
            const total = tenure * monthly;
            totalChargesInput.value = total.toFixed(2);
        }
    }

    tenureInput.addEventListener('change', updateTotalCharges);
    monthlyChargesInput.addEventListener('change', updateTotalCharges);

    // Form submission
    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        // Get form data
        const formData = {
            contract: document.getElementById('contract').value,
            tenure: parseFloat(document.getElementById('tenure').value),
            monthlycharges: parseFloat(document.getElementById('monthlycharges').value),
            totalcharges: parseFloat(document.getElementById('totalcharges').value) || 0
        };

        // Validate
        if (!formData.contract || !formData.tenure || !formData.monthlycharges) {
            alert('Please fill in all required fields');
            return;
        }

        // Show loading state
        const btnText = document.querySelector('.btn-text');
        const btnLoader = document.querySelector('.btn-loader');
        const submitBtn = document.querySelector('.btn-primary');

        btnText.style.display = 'none';
        btnLoader.style.display = 'flex';
        submitBtn.disabled = true;

        try {
            // Make prediction request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();

            // Display results
            displayResults(result, formData);

            // Scroll to results
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while making the prediction. Please try again.');
        } finally {
            // Reset loading state
            btnText.style.display = 'inline';
            btnLoader.style.display = 'none';
            submitBtn.disabled = false;
        }
    });
});

/**
 * Display prediction results
 */
function displayResults(result, customerData) {
    const resultsSection = document.getElementById('resultsSection');
    const statusIndicator = document.getElementById('statusIndicator');
    const statusTitle = document.getElementById('statusTitle');
    const statusMessage = document.getElementById('statusMessage');
    const predictionValue = document.getElementById('predictionValue');
    const probabilityValue = document.getElementById('probabilityValue');
    const riskLevel = document.getElementById('riskLevel');
    const recommendation = document.getElementById('recommendation');
    const gaugePercentage = document.getElementById('gaugePercentage');
    const gaugeFill = document.getElementById('gaugeFill');

    const probability = result.churn_probability;
    const willChurn = result.churn;

    // Update gauge
    const percentage = Math.round(probability * 100);
    gaugePercentage.textContent = percentage + '%';

    // Calculate stroke-dashoffset for gauge animation
    // Arc length ≈ 219.8 (for 180 degree arc with radius 70)
    const dashoffset = 219.8 * (1 - probability);
    gaugeFill.style.strokeDashoffset = dashoffset;

    // Determine risk level
    let riskLevelText = '';
    if (probability < 0.3) {
        riskLevelText = '🟢 Low Risk';
    } else if (probability < 0.6) {
        riskLevelText = '🟡 Medium Risk';
    } else {
        riskLevelText = '🔴 High Risk';
    }

    // Update status
    if (willChurn) {
        statusIndicator.className = 'status-indicator churn';
        statusIndicator.textContent = '⚠️';
        statusTitle.textContent = 'Likely to Churn';
        statusMessage.textContent = 'This customer shows signs of potential churn.';
    } else {
        statusIndicator.className = 'status-indicator safe';
        statusIndicator.textContent = '✓';
        statusTitle.textContent = 'Likely to Stay';
        statusMessage.textContent = 'This customer appears to be satisfied.';
    }

    // Update details
    predictionValue.textContent = willChurn ? '🔴 Will Churn' : '🟢 Won\'t Churn';
    probabilityValue.textContent = (probability * 100).toFixed(2) + '%';
    riskLevel.textContent = riskLevelText;

    // Generate recommendation
    let recommendationHTML = '';
    if (willChurn) {
        recommendationHTML = `
            <div class="recommendation churn">
                <strong>⚠️ Action Required:</strong>
                <p>This customer has a ${percentage}% probability of churning. Consider:</p>
                <ul>
                    <li>Offering special retention incentives or discounts</li>
                    <li>Reaching out with personalized customer service</li>
                    <li>Reviewing their service satisfaction</li>
                    <li>Offering contract upgrades with benefits</li>
                </ul>
            </div>
        `;
    } else {
        recommendationHTML = `
            <div class="recommendation safe">
                <strong>✓ Positive Outlook:</strong>
                <p>This customer shows low churn risk (${percentage}%). Continue:</p>
                <ul>
                    <li>Regular engagement and excellent service</li>
                    <li>Loyalty rewards and recognition programs</li>
                    <li>Proactive support and issue resolution</li>
                    <li>Premium features and service upgrades</li>
                </ul>
            </div>
        `;
    }
    recommendation.innerHTML = recommendationHTML;

    // Display customer info
    const contractDisplay = customerData.contract.replace('-', ' ').replace('_', ' ');
    console.log('Prediction for:', {
        contract: contractDisplay,
        tenure: customerData.tenure + ' months',
        monthlyCharges: '$' + customerData.monthlycharges.toFixed(2),
        probability: probability,
        willChurn: willChurn
    });

    // Show results section
    resultsSection.style.display = 'block';
}

/**
 * Reset form and hide results
 */
function resetForm() {
    document.getElementById('predictionForm').reset();
    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('contract').focus();
}

/**
 * Alternative: Send data via fetch to /api/predict for JSON response
 */
async function sendPredictionRequest(formData) {
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const result = await response.json();
        return result;

    } catch (error) {
        console.error('Error during prediction:', error);
        throw error;
    }
}

/**
 * Format currency
 */
function formatCurrency(value) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD'
    }).format(value);
}

/**
 * Format contract type for display
 */
function formatContractType(contract) {
    return contract
        .split('-')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}
