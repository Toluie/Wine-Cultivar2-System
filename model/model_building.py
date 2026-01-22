import os
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

class WineClassifierSystem:
    """
    A class to handle the end-to-end pipeline of loading, 
    preprocessing, training, and saving the wine cultivar model.
    """
    
    def __init__(self):
        self.dataset = None
        self.features = None
        self.labels = None
        self.scaler = StandardScaler()
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Define relevant columns for our analysis
        self.attributes_of_interest = [
            'alcohol',
            'flavanoids',
            'color_intensity',
            'hue',
            'od280/od315_of_diluted_wines',
            'proline'
        ]

    def acquire_data(self):
        """Loads the wine dataset and prepares the initial DataFrame."""
        print("Initialising data acquisition...")
        raw_data = load_wine()
        self.dataset = pd.DataFrame(data=raw_data.data, columns=raw_data.feature_names)
        self.dataset['target_class'] = raw_data.target
        self.target_names = raw_data.target_names
        
    def prepare_pipeline(self):
        """Filters features and splits the data for training/testing."""
        print("Refining feature matrix and splitting data...")
        X_matrix = self.dataset[self.attributes_of_interest]
        y_vector = self.dataset['target_class']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_matrix, y_vector, test_size=0.20, random_state=42
        )
        
        # Standardise the features
        print("Applying standard scaling...")
        X_train_processed = self.scaler.fit_transform(X_train)
        X_test_processed = self.scaler.transform(X_test)
        
        return X_train_processed, X_test_processed, y_train, y_test

    def execute_training(self, train_X, train_y):
        """Fits the Random Forest model to the training data."""
        print("Executing model training sequence...")
        self.classifier.fit(train_X, train_y)

    def evaluate_performance(self, test_X, test_y):
        """Calculates accuracy and generates a classification report."""
        print("Performing validation checks...")
        predictions = self.classifier.predict(test_X)
        acc_val = accuracy_score(test_y, predictions)
        metrics_summary = classification_report(test_y, predictions, target_names=self.target_names)
        
        print(f"Operational Accuracy: {acc_val:.4f}")
        print("Analysis Summary:")
        print(metrics_summary)

    def export_assets(self, model_out='model/wine_cultivar_model.pkl', scaler_out='model/scaler.pkl'):
        """Serializes the model and scaler to disk."""
        print(f"Exporting model architecture to {model_out}...")
        joblib.dump(self.classifier, model_out)
        print(f"Exporting feature scaler to {scaler_out}...")
        joblib.dump(self.scaler, scaler_out)

if __name__ == "__main__":
    # Ensure the storage directory exist
    if not os.path.exists('model'):
        os.makedirs('model')
        
    system = WineClassifierSystem()
    system.acquire_data()
    X_train_p, X_test_p, y_train_p, y_test_p = system.prepare_pipeline()
    system.execute_training(X_train_p, y_train_p)
    system.evaluate_performance(X_test_p, y_test_p)
    system.export_assets()
    
    print("Workflow finalised successfully.")
