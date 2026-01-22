import os
import joblib
import numpy as np
from flask import Flask, render_template, request

# Application Configuration
SERVER_APP = Flask(__name__)

class PredictionService:
    """Service to handle model loading and inference logic."""
    
    def __init__(self, model_filename, scaler_filename):
        self.base_dir = os.path.dirname(__file__)
        self.ml_model = self._load_asset(model_filename)
        self.feature_scaler = self._load_asset(scaler_filename)
        
    def _load_asset(self, filename):
        """Internal helper to load pickled files."""
        full_path = os.path.join(self.base_dir, 'model', filename)
        try:
            return joblib.load(full_path)
        except Exception as err:
            print(f"Critical Error: Unable to load asset {filename} from {full_path}. Details: {err}")
            return None

    def get_cultivar_name(self, index):
        """Maps numerical index to human-readable cultivar names."""
        mapping = {0: "Cultivar A", 1: "Cultivar B", 2: "Cultivar C"}
        return mapping.get(index, f"Unidentified (Class {index})")

    def run_inference(self, data_packet):
        """Processes raw input data and returns a prediction string."""
        if self.ml_model is None or self.feature_scaler is None:
            return "Server configuration error: ML components missing."

        try:
            # Structuring input for the model
            input_vector = np.array([data_packet])
            
            # Feature normalization
            normalized_vector = self.feature_scaler.transform(input_vector)
            
            # Classification
            raw_prediction = self.ml_model.predict(normalized_vector)
            class_id = raw_prediction[0]
            
            return f"Predicted Origin: {self.get_cultivar_name(class_id)}"
            
        except (ValueError, TypeError):
            return "Invalid numerical values provided in the form."
        except Exception as err:
            return f"An unexpected error occurred: {str(err)}"

# Instantiate the service
INFERENCE_ENGINE = PredictionService('wine_cultivar_model.pkl', 'scaler.pkl')

@SERVER_APP.route('/', methods=['GET', 'POST'])
def dashboard():
    """Main route to display the interactive dashboard."""
    output_message = ""
    
    if request.method == 'POST':
        try:
            # Extracting parameters from the web form
            form_payload = [
                float(request.form.get('alcohol', 0)),
                float(request.form.get('flavanoids', 0)),
                float(request.form.get('color_intensity', 0)),
                float(request.form.get('hue', 0)),
                float(request.form.get('od280', 0)),
                float(request.form.get('proline', 0))
            ]
            
            # Get prediction results
            output_message = INFERENCE_ENGINE.run_inference(form_payload)
            
        except Exception as e:
            output_message = f"Submission error: {e}"

    return render_template('index.html', prediction_text=output_message)

if __name__ == '__main__':
    # Running the Flask development server
    SERVER_APP.run(host='0.0.0.0', port=5000, debug=False)
