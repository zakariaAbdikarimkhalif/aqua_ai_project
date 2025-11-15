import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
import joblib
import os

from utils.data_loader import load_water_quality_data

class WaterQualityModel:
    def __init__(self):
        self.model = None
        self.imputer = None
        self.feature_names = None
        
    def prepare_data(self, df):
        """Prepare and clean the data for training"""
        # Make a copy to avoid modifying original data
        data = df.copy()
        
        # Define feature columns (matching the dataset structure)
        feature_cols = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
                       'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
        
        # Handle missing values
        self.imputer = SimpleImputer(strategy='median')
        data[feature_cols] = self.imputer.fit_transform(data[feature_cols])
        
        X = data[feature_cols]
        y = data['Potability']
        
        self.feature_names = feature_cols
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        """Train the Random Forest model"""
        print("Loading water quality data...")
        df = load_water_quality_data()
        
        print("Preparing data for training...")
        X, y = self.prepare_data(df)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Create and train model
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='accuracy')
        
        print(f"\n=== Model Training Results ===")
        print(f"Training Accuracy: {train_score:.4f}")
        print(f"Test Accuracy: {test_score:.4f}")
        print(f"Cross-validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Test set predictions
        y_pred = self.model.predict(X_test)
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return self.model
    
    def predict(self, features):
        """Make prediction on new data"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Ensure features are in correct order
        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        return prediction, probability
    
    def save_model(self, model_path='water_quality_model.joblib'):
        """Save the trained model and imputer"""
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        model_data = {
            'model': self.model,
            'imputer': self.imputer,
            'feature_names': self.feature_names
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='water_quality_model.joblib'):
        """Load a trained model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {model_path} not found")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.imputer = model_data['imputer']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from {model_path}")

def main():
    """Main function to train and save the model"""
    # Initialize and train model
    water_model = WaterQualityModel()
    water_model.train()
    
    # Save the trained model
    water_model.save_model('water_quality_model.joblib')
    print("✅ Model training completed and saved successfully!")

if __name__ == "__main__":
    main()