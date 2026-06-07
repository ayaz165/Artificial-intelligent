from flask import Flask, render_template, request, jsonify, send_file
import pickle
import numpy as np
import anthropic
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io
import datetime

app = Flask(__name__)

ANTHROPIC_API_KEY ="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"

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('symptoms.pkl', 'rb') as f:
    all_symptoms = pickle.load(f)

def get_risk_level(disease):
    high_risk = ['Heart attack', 'Tuberculosis', 'Malaria', 'Dengue', 'Hepatitis B',
                 'Hepatitis C', 'Hepatitis D', 'Pneumonia', 'Paralysis']
    medium_risk = ['Diabetes', 'Hypertension', 'Jaundice', 'Typhoid', 'Hepatitis A',
                   'Hepatitis E', 'Alcoholic hepatitis', 'Hyperthyroidism', 'Hypothyroidism']
    if disease in high_risk:
        return 'High', '#e74c3c'
    elif disease in medium_risk:
        return 'Medium', '#f39c12'
    else:
        return 'Low', '#27ae60'

def get_ai_explanation(disease, symptoms, risk):
    if risk == 'High':
        return f"{disease} is a serious condition requiring immediate medical attention. Symptoms — {', '.join(symptoms[:3])} — are strong indicators. Please visit a doctor immediately."
    elif risk == 'Medium':
        return f"{disease} is a moderate condition. Symptoms — {', '.join(symptoms[:3])} — suggest this diagnosis. Consult a doctor within 24-48 hours."
    else:
        return f"{disease} is a common condition. Symptoms — {', '.join(symptoms[:3])} — are typical indicators. Rest, stay hydrated, and see a doctor if symptoms worsen."
    return message.content[0].text
@app.route('/')
def index():
    return render_template('index.html', symptoms=all_symptoms)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        selected_symptoms = data.get('symptoms', [])
        features = [1 if s in selected_symptoms else 0 for s in all_symptoms]
        features = np.array(features).reshape(1, -1)
        prediction = model.predict(features)[0]
        risk, color = get_risk_level(prediction)
        explanation = get_ai_explanation(prediction, selected_symptoms, risk)
        
        return jsonify({
            'disease': str(prediction),
            'risk': risk,
            'risk_color': color,
            'explanation': explanation,
            'symptoms': selected_symptoms
        })
    except Exception as e:
        print("ERROR:", str(e))
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    data = request.json
    disease = data.get('disease', '')
    risk = data.get('risk', '')
    explanation = data.get('explanation', '')
    symptoms = data.get('symptoms', [])

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    c.setFillColorRGB(0.1, 0.32, 0.47)
    c.rect(0, height-80, width, 80, fill=1)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(40, height-45, "AI Disease Prediction Report")
    c.setFont("Helvetica", 11)
    c.drawString(40, height-65, f"Date: {datetime.datetime.now().strftime('%B %d, %Y')}")

    c.setFillColorRGB(0.1, 0.32, 0.47)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, height-120, f"Predicted Disease: {disease}")

    if risk == 'High':
        c.setFillColorRGB(0.91, 0.3, 0.24)
    elif risk == 'Medium':
        c.setFillColorRGB(0.95, 0.61, 0.07)
    else:
        c.setFillColorRGB(0.15, 0.68, 0.38)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(40, height-150, f"Risk Level: {risk}")

    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, height-185, "Reported Symptoms:")
    c.setFont("Helvetica", 10)
    symptom_text = ', '.join(symptoms)
    c.drawString(40, height-202, symptom_text[:95])
    if len(symptom_text) > 95:
        c.drawString(40, height-216, symptom_text[95:190])

    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, height-245, "AI Analysis:")
    c.setFont("Helvetica", 11)
    words = explanation.split()
    lines, line = [], []
    for word in words:
        if len(' '.join(line + [word])) < 85:
            line.append(word)
        else:
            lines.append(' '.join(line))
            line = [word]
    lines.append(' '.join(line))
    y = height - 265
    for l in lines[:12]:
        c.drawString(40, y, l)
        y -= 18

    c.setFillColorRGB(0.1, 0.32, 0.47)
    c.rect(0, 0, width, 40, fill=1)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica", 9)
    c.drawString(40, 15, "AI-generated report. Please consult a qualified doctor for medical advice.")

    c.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name='health_report.pdf', mimetype='application/pdf')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)