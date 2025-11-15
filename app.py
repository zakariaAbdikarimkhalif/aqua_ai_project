import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="AquaAI - Water Quality Assessor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .warning-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class WaterQualityApp:
    def __init__(self):
        self.model = None
        self.imputer = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        try:
            if os.path.exists('water_quality_model.joblib'):
                model_data = joblib.load('water_quality_model.joblib')
                self.model = model_data['model']
                self.imputer = model_data['imputer']
                self.feature_names = model_data['feature_names']
            else:
                st.warning("⚠️ Model not found. Please run model.py first to train the model.")
        except Exception as e:
            st.error(f"Error loading model: {e}")
    
    def predict_water_quality(self, input_features):
        """Make prediction using the trained model"""
        if self.model is None:
            return None, None, "Model not loaded"
        
        try:
            # Prepare features in correct order
            features_array = np.array([input_features[col] for col in self.feature_names]).reshape(1, -1)
            
            # Handle missing values if any
            features_array = self.imputer.transform(features_array)
            
            # Make prediction
            prediction = self.model.predict(features_array)[0]
            probability = self.model.predict_proba(features_array)[0]
            
            return prediction, probability, "Success"
        except Exception as e:
            return None, None, str(e)
    
    def create_parameter_inputs(self):
        """Create input fields for water quality parameters"""
        st.sidebar.header("🔬 Water Quality Parameters")
        
        parameters = {
            'ph': {'min': 0.0, 'max': 14.0, 'default': 7.0, 'step': 0.1, 'label': 'pH Level'},
            'Hardness': {'min': 0, 'max': 300, 'default': 150, 'step': 1, 'label': 'Hardness (mg/L)'},
            'Solids': {'min': 0, 'max': 50000, 'default': 20000, 'step': 100, 'label': 'Total Dissolved Solids (mg/L)'},
            'Chloramines': {'min': 0.0, 'max': 10.0, 'default': 4.0, 'step': 0.1, 'label': 'Chloramines (ppm)'},
            'Sulfate': {'min': 0, 'max': 500, 'default': 250, 'step': 1, 'label': 'Sulfate (mg/L)'},
            'Conductivity': {'min': 0, 'max': 1000, 'default': 400, 'step': 1, 'label': 'Conductivity (μS/cm)'},
            'Organic_carbon': {'min': 0.0, 'max': 30.0, 'default': 15.0, 'step': 0.1, 'label': 'Organic Carbon (ppm)'},
            'Trihalomethanes': {'min': 0.0, 'max': 150.0, 'default': 40.0, 'step': 0.1, 'label': 'Trihalomethanes (μg/L)'},
            'Turbidity': {'min': 0.0, 'max': 10.0, 'default': 3.0, 'step': 0.1, 'label': 'Turbidity (NTU)'}
        }
        
        user_inputs = {}
        for param, config in parameters.items():
            user_inputs[param] = st.sidebar.slider(
                config['label'],
                min_value=config['min'],
                max_value=config['max'],
                value=config['default'],
                step=config['step'],
                help=f"Recommended range for {param}"
            )
        
        return user_inputs
    
    def display_results(self, prediction, probability, user_inputs):
        """Display prediction results with visualization"""
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📊 Assessment Results")
            
            if prediction == 1:
                st.markdown("""
                <div class="success-box">
                    <h3>✅ POTABLE WATER</h3>
                    <p>This water is predicted to be <b>SAFE</b> for drinking based on the provided parameters.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h3>🚨 NON-POTABLE WATER</h3>
                    <p>This water is predicted to be <b>UNSAFE</b> for drinking based on the provided parameters.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence metrics
            confidence = probability[prediction] * 100
            st.metric("Prediction Confidence", f"{confidence:.1f}%")
            
            # Probability breakdown
            prob_df = pd.DataFrame({
                'Class': ['Non-Potable', 'Potable'],
                'Probability': [probability[0]*100, probability[1]*100]
            })
            
            fig = go.Figure(data=[
                go.Bar(x=prob_df['Class'], y=prob_df['Probability'], 
                      marker_color=['#ff6b6b', '#51cf66'])
            ])
            fig.update_layout(
                title="Probability Distribution",
                yaxis_title="Probability (%)",
                yaxis_range=[0, 100]
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📈 Parameter Analysis")
            self.create_radar_chart(user_inputs)
            
            # Display parameter values
            st.subheader("🧪 Input Parameters")
            param_df = pd.DataFrame(list(user_inputs.items()), columns=['Parameter', 'Value'])
            st.dataframe(param_df, use_container_width=True, hide_index=True)
    
    def create_radar_chart(self, user_inputs):
        """Create a radar chart for parameter visualization"""
        # Normalize values for radar chart (0-1 scale)
        normalized_values = []
        parameter_names = []
        
        max_values = {
            'ph': 14.0, 'Hardness': 300, 'Solids': 50000, 
            'Chloramines': 10.0, 'Sulfate': 500, 'Conductivity': 1000,
            'Organic_carbon': 30.0, 'Trihalomethanes': 150.0, 'Turbidity': 10.0
        }
        
        for param, value in user_inputs.items():
            normalized_values.append(value / max_values[param])
            parameter_names.append(param)
        
        # Create radar chart
        fig = go.Figure(data=go.Scatterpolar(
            r=normalized_values + [normalized_values[0]],  # Close the circle
            theta=parameter_names + [parameter_names[0]],  # Close the circle
            fill='toself',
            line=dict(color='#1f77b4'),
            name="Your Water Sample"
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            showlegend=False,
            title="Water Quality Parameter Profile"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def run(self):
        """Main application runner"""
        # Header
        st.markdown('<h1 class="main-header">💧 AquaAI Water Quality Assessor</h1>', unsafe_allow_html=True)
        st.markdown("### AI-Powered Water Potability Prediction: Clean Water and Sanitation")
        
        # Introduction
        st.markdown("""
        This application uses machine learning to assess water quality based on key chemical parameters. 
        Enter the water quality measurements below to get an instant AI-powered assessment.
        """)
        
        # Model status
        if self.model is not None:
            st.sidebar.success("✅ Model loaded successfully!")
        else:
            st.sidebar.error("❌ Model not loaded")
        
        # User inputs
        user_inputs = self.create_parameter_inputs()
        
        # Prediction button
        if st.sidebar.button("🚀 Assess Water Quality", type="primary", use_container_width=True):
            if self.model is None:
                st.error("Model not available. Please ensure the model is trained and saved.")
            else:
                with st.spinner("Analyzing water quality parameters..."):
                    prediction, probability, status = self.predict_water_quality(user_inputs)
                
                if status == "Success":
                    self.display_results(prediction, probability, user_inputs)
                else:
                    st.error(f"Prediction error: {status}")
        
        # Information section
        with st.expander("ℹ️ About this Application & SDG 6"):
            st.markdown("""
            **Clean Water and Sanitation**
            
            This application supports SDG 6 by providing accessible water quality assessment tools 
            to help communities monitor and ensure safe drinking water.
            
            **How it works:**
            - Uses machine learning trained on water quality data
            - Analyzes 9 key chemical parameters
            - Provides instant potability assessment
            - Visualizes parameter profiles
            
            **Disclaimer:** This is a demonstration tool I developed for educational purposes. 
            Always consult professional water testing services for critical decisions.
            """)
        
        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: gray;'>"
            "Clean Water and Sanitation | AquaAI © 2025"
            "</div>", 
            unsafe_allow_html=True
        )

# Run the application
if __name__ == "__main__":
    app = WaterQualityApp()
    app.run()