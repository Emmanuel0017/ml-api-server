from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the model and data
print("Loading model and data...")
try:
    model = joblib.load('disease_model_final.pkl')
    symptom_names = joblib.load('symptom_names.pkl')
    disease_labels = joblib.load('disease_labels.pkl')
    print(f"✓ Model loaded: {len(disease_labels)} diseases, {len(symptom_names)} symptoms")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    raise

@app.route('/')
def home():
    return jsonify({
        'message': 'Medical Diagnosis API',
        'status': 'active',
        'endpoints': {
            '/': 'This info page',
            '/api/health': 'Health check',
            '/api/symptoms': 'Get all symptoms',
            '/api/diseases': 'Get all diseases',
            '/api/diagnose': 'POST - Get diagnosis (send symptoms)',
            '/api/batch-diagnose': 'POST - Get batch diagnosis'
        },
        'model_info': {
            'disease_count': len(disease_labels),
            'symptom_count': len(symptom_names),
            'model_type': 'Random Forest'
        }
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'disease_count': len(disease_labels),
        'symptom_count': len(symptom_names)
    })

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    """Get all available symptoms"""
    return jsonify({
        'symptoms': symptom_names,
        'count': len(symptom_names)
    })

@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Get all possible diseases"""
    return jsonify({
        'diseases': disease_labels,
        'count': len(disease_labels)
    })

@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    """Get diagnosis based on symptoms"""
    try:
        data = request.get_json()
        
        if not data or 'symptoms' not in data:
            return jsonify({
                'error': 'Please provide symptoms array in the request body',
                'example': {'symptoms': [1, 0, 1, ...]}  # 132 values
            }), 400
        
        symptoms = data['symptoms']
        
        # Validate input
        if len(symptoms) != len(symptom_names):
            return jsonify({
                'error': f'Expected {len(symptom_names)} symptoms, got {len(symptoms)}',
                'expected_count': len(symptom_names)
            }), 400
        
        # Convert to DataFrame
        symptoms_df = pd.DataFrame([symptoms], columns=symptom_names)
        
        # Make prediction
        prediction = model.predict(symptoms_df)[0]
        probabilities = model.predict_proba(symptoms_df)[0]
        
        # Get top 5 predictions
        top_indices = np.argsort(probabilities)[-5:][::-1]
        top_predictions = [
            {
                'disease': disease_labels[idx],
                'probability': float(probabilities[idx]),
                'percentage': float(probabilities[idx] * 100)
            }
            for idx in top_indices if probabilities[idx] > 0
        ]
        
        # Get feature importance for this prediction
        feature_importance = dict(zip(symptom_names, model.feature_importances_))
        
        # Get contributing symptoms (present symptoms with high importance)
        present_symptoms = []
        for i, (symptom, value) in enumerate(zip(symptom_names, symptoms)):
            if value == 1:
                present_symptoms.append({
                    'name': symptom,
                    'importance': float(feature_importance[symptom])
                })
        
        # Sort by importance
        present_symptoms.sort(key=lambda x: x['importance'], reverse=True)
        
        response = {
            'diagnosis': {
                'primary_disease': prediction,
                'confidence': float(probabilities[disease_labels.index(prediction)]),
                'top_predictions': top_predictions
            },
            'symptoms_analysis': {
                'total_present': sum(symptoms),
                'present_symptoms': [s['name'] for s in present_symptoms[:10]],  # Top 10
                'key_contributors': present_symptoms[:5]  # Top 5 most important
            },
            'metadata': {
                'model_confidence_threshold': 0.5,
                'timestamp': pd.Timestamp.now().isoformat()
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'message': 'Error processing diagnosis request'
        }), 500

@app.route('/api/batch-diagnose', methods=['POST'])
def batch_diagnose():
    """Get diagnosis for multiple patients at once"""
    try:
        data = request.get_json()
        
        if not data or 'patients' not in data:
            return jsonify({'error': 'Please provide patients array'}), 400
        
        patients = data['patients']
        results = []
        
        for i, patient_symptoms in enumerate(patients):
            if len(patient_symptoms) != len(symptom_names):
                results.append({
                    'patient_id': i,
                    'error': f'Expected {len(symptom_names)} symptoms, got {len(patient_symptoms)}'
                })
                continue
            
            # Convert to DataFrame
            symptoms_df = pd.DataFrame([patient_symptoms], columns=symptom_names)
            
            # Make prediction
            prediction = model.predict(symptoms_df)[0]
            probabilities = model.predict_proba(symptoms_df)[0]
            
            results.append({
                'patient_id': i,
                'diagnosis': prediction,
                'confidence': float(probabilities[disease_labels.index(prediction)]),
                'present_symptoms': sum(patient_symptoms)
            })
        
        return jsonify({
            'batch_results': results,
            'total_patients': len(results),
            'successful_predictions': len([r for r in results if 'error' not in r])
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/symptom-check', methods=['POST'])
def symptom_check():
    """Check if symptoms are valid and get suggestions"""
    try:
        data = request.get_json()
        
        if not data or 'symptom_query' not in data:
            return jsonify({'error': 'Please provide symptom_query'}), 400
        
        query = data['symptom_query'].lower()
        
        # Find matching symptoms
        matches = [symptom for symptom in symptom_names if query in symptom.lower()]
        
        # Categorize symptoms
        categories = {
            'pain': [s for s in symptom_names if 'pain' in s],
            'fever': [s for s in symptom_names if 'fever' in s],
            'skin': [s for s in symptom_names if any(word in s for word in ['rash', 'itching', 'skin', 'yellow'])],
            'respiratory': [s for s in symptom_names if any(word in s for word in ['cough', 'breath', 'nose', 'throat'])],
            'digestive': [s for s in symptom_names if any(word in s for word in ['vomit', 'nausea', 'diarrhoea', 'stomach', 'abdominal'])]
        }
        
        return jsonify({
            'query': query,
            'exact_matches': matches[:10],  # Limit to 10
            'match_count': len(matches),
            'categories': {k: len(v) for k, v in categories.items()}
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n🚀 Medical Diagnosis API starting on port {port}")
    print(f"📡 Access at: http://localhost:{port}")
    print(f"🏥 Endpoints available:")
    print(f"   http://localhost:{port}/")
    print(f"   http://localhost:{port}/api/health")
    print(f"   http://localhost:{port}/api/symptoms")
    print(f"   http://localhost:{port}/api/diseases")
    print(f"   http://localhost:{port}/api/diagnose")
    print("\nUse Ctrl+C to stop the server")
    
    app.run(host='0.0.0.0', port=port, debug=True)