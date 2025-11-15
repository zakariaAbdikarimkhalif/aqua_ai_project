import pandas as pd
import requests
import io
from sklearn.datasets import make_classification
import numpy as np

def load_water_quality_data():
    """
    Load water quality data from online source or generate synthetic data as fallback
    """
    try:
        # Try to load from UCI ML Repository or similar source
        url = "https://raw.githubusercontent.com/dataprofessor/data/master/water_potability.csv"
        response = requests.get(url)
        response.raise_for_status()
        
        df = pd.read_csv(io.StringIO(response.text))
        st.success("✅ Successfully loaded water quality dataset from online source")
        return df
        
    except Exception as e:
        print(f"Online dataset not available, generating synthetic data: {e}")
        # Generate realistic synthetic water quality data
        return generate_synthetic_data()

def generate_synthetic_data():
    """
    Generate realistic synthetic water quality data when online source is unavailable
    """
    np.random.seed(42)
    n_samples = 2000
    
    # Realistic ranges for water quality parameters
    data = {
        'ph': np.random.normal(7.0, 1.5, n_samples),
        'Hardness': np.random.normal(150, 50, n_samples),
        'Solids': np.random.normal(20000, 10000, n_samples),
        'Chloramines': np.random.normal(4.0, 2.0, n_samples),
        'Sulfate': np.random.normal(250, 100, n_samples),
        'Conductivity': np.random.normal(400, 150, n_samples),
        'Organic_carbon': np.random.normal(15.0, 5.0, n_samples),
        'Trihalomethanes': np.random.normal(40.0, 20.0, n_samples),
        'Turbidity': np.random.normal(3.0, 1.5, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create realistic target variable based on water quality thresholds
    def calculate_potability(row):
        score = 0
        # pH should be between 6.5 and 8.5
        if 6.5 <= row['ph'] <= 8.5:
            score += 1
        # Hardness reasonable range
        if 50 <= row['Hardness'] <= 250:
            score += 1
        # Other quality checks
        if row['Chloramines'] <= 4.0:
            score += 1
        if row['Trihalomethanes'] <= 80.0:
            score += 1
        if row['Turbidity'] <= 5.0:
            score += 1
            
        return 1 if score >= 4 else 0
    
    df['Potability'] = df.apply(calculate_potability, axis=1)
    
    # Add some noise to make it more realistic
    mask = np.random.random(n_samples) < 0.1
    df.loc[mask, 'Potability'] = 1 - df.loc[mask, 'Potability']
    
    return df