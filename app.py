# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('heart.csv')
    return df

# Preprocess data
@st.cache_data
def preprocess_data(df):
    X = df.drop('target', axis=1)
    y = df['target']
    
    numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    return X_train_pca, X_test_pca, y_train, y_test, scaler, pca, X.columns, numerical_cols

# Train models
@st.cache_resource
def train_models(X_train, y_train):
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, solver='liblinear'),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
    
    return trained_models

# Main app
def main():
    # Header
    st.markdown("""
        <div class="main-header">
            <h1 style="color: white; margin: 0;">❤️ Heart Disease Prediction Dashboard</h1>
            <p style="color: white; margin-top: 0.5rem;">Machine Learning Model for Cardiovascular Risk Assessment</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load data
    try:
        df = load_data()
        X_train_pca, X_test_pca, y_train, y_test, scaler, pca, feature_names, numerical_cols = preprocess_data(df)
        models = train_models(X_train_pca, y_train)
    except FileNotFoundError:
        st.error("Please ensure 'heart.csv' is in the same directory as this script")
        st.info("You can download the dataset from: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset")
        return
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/4228/4228726.png", width=100)
        st.title("Navigation")
        page = st.radio("Go to", ["📊 Data Overview", "📈 Model Performance", "🔬 Predict Patient", "📉 Feature Analysis"])
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
            This dashboard uses machine learning to predict heart disease risk based on clinical parameters.
            
            **Features:**
            - Age
            - Sex
            - Chest Pain Type
            - Resting Blood Pressure
            - Cholesterol
            - Fasting Blood Sugar
            - Resting ECG
            - Max Heart Rate
            - Exercise Angina
            - ST Depression
            - Slope
            - Number of vessels
            - Thalassemia
        """)
    
    # Data Overview Page
    if page == "📊 Data Overview":
        st.header("📊 Dataset Overview")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", df.shape[0])
        with col2:
            st.metric("Features", df.shape[1] - 1)
        with col3:
            heart_disease_pct = (df['target'].sum() / len(df)) * 100
            st.metric("Heart Disease Prevalence", f"{heart_disease_pct:.1f}%")
        
        # Target distribution
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Target Distribution")
            fig = px.pie(
                values=df['target'].value_counts().values,
                names=['No Disease', 'Heart Disease'],
                title='Heart Disease Distribution',
                color_discrete_sequence=['#00ff87', '#60efff']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Age Distribution by Target")
            fig = px.box(
                df, x='target', y='age',
                title='Age Distribution by Heart Disease Status',
                labels={'target': 'Heart Disease', 'age': 'Age'},
                color='target',
                color_discrete_sequence=['#00ff87', '#60efff']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlations
        st.subheader("Feature Correlation Matrix")
        correlation_matrix = df.corr()
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu",
            title="Feature Correlations"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        with st.expander("View Raw Data"):
            st.dataframe(df, use_container_width=True)
    
    # Model Performance Page
    elif page == "📈 Model Performance":
        st.header("📈 Model Performance Comparison")
        
        # Evaluate all models
        results = []
        for name, model in models.items():
            y_pred = model.predict(X_test_pca)
            y_proba = model.predict_proba(X_test_pca)[:, 1]
            
            results.append({
                'Model': name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred),
                'Recall': recall_score(y_test, y_pred),
                'F1 Score': f1_score(y_test, y_pred),
                'ROC-AUC': roc_auc_score(y_test, y_proba)
            })
        
        results_df = pd.DataFrame(results)
        
        # Metrics comparison
        st.subheader("Model Metrics Comparison")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Metrics Comparison", "ROC-AUC Scores"))
        
        # Bar chart for metrics
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
        for model in results_df['Model'].unique():
            model_data = results_df[results_df['Model'] == model]
            fig.add_trace(
                go.Bar(name=model, x=metrics, y=model_data[metrics].values[0]),
                row=1, col=1
            )
        
        # ROC-AUC bar chart
        fig.add_trace(
            go.Bar(x=results_df['Model'], y=results_df['ROC-AUC'], name='ROC-AUC'),
            row=1, col=2
        )
        
        fig.update_layout(height=500, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance table
        st.subheader("Performance Metrics Table")
        st.dataframe(
            results_df.style.background_gradient(subset=['Accuracy', 'ROC-AUC'], cmap='RdYlGn'),
            use_container_width=True
        )
        
        # Confusion matrices
        st.subheader("Confusion Matrices")
        col1, col2, col3 = st.columns(3)
        
        for idx, (name, model) in enumerate(models.items()):
            y_pred = model.predict(X_test_pca)
            cm = confusion_matrix(y_test, y_pred)
            
            fig = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['No Disease', 'Heart Disease'],
                y=['No Disease', 'Heart Disease'],
                title=name,
                color_continuous_scale="Blues"
            )
            
            if idx == 0:
                with col1:
                    st.plotly_chart(fig, use_container_width=True)
            elif idx == 1:
                with col2:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                with col3:
                    st.plotly_chart(fig, use_container_width=True)
        
        # ROC Curves
        st.subheader("ROC Curves Comparison")
        fig = go.Figure()
        
        for name, model in models.items():
            y_proba = model.predict_proba(X_test_pca)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{name} (AUC = {auc:.3f})'
            ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))
        
        fig.update_layout(
            title='ROC Curves',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=700,
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Predict Patient Page
    elif page == "🔬 Predict Patient":
        st.header("🔬 Heart Disease Risk Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Patient Information")
            age = st.slider("Age", 20, 80, 55)
            sex = st.selectbox("Sex", ["Male", "Female"])
            cp = st.selectbox("Chest Pain Type", 
                            ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 130)
            chol = st.slider("Cholesterol (mg/dl)", 100, 600, 240)
        
        with col2:
            st.subheader("Additional Parameters")
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
            restecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])
            thalach = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)
            exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
            oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.2, 1.0, 0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])
            ca = st.slider("Number of Major Vessels", 0, 4, 0)
            thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
        
        # Convert categorical to numerical
        sex_val = 1 if sex == "Male" else 0
        cp_val = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}[cp]
        fbs_val = 1 if fbs == "Yes" else 0
        restecg_val = {"Normal": 0, "ST-T Abnormality": 1, "Left Ventricular Hypertrophy": 2}[restecg]
        exang_val = 1 if exang == "Yes" else 0
        slope_val = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}[slope]
        thal_val = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}[thal]
        
        # Prepare input for prediction
        input_data = pd.DataFrame([{
            'age': age,
            'sex': sex_val,
            'cp': cp_val,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': fbs_val,
            'restecg': restecg_val,
            'thalach': thalach,
            'exang': exang_val,
            'oldpeak': oldpeak,
            'slope': slope_val,
            'ca': ca,
            'thal': thal_val
        }])
        
        # Scale and transform
        input_scaled = input_data.copy()
        input_scaled[numerical_cols] = scaler.transform(input_data[numerical_cols])
        input_pca = pca.transform(input_scaled)
        
        # Model selection
        st.subheader("Select Model for Prediction")
        selected_model_name = st.selectbox("Choose Model", list(models.keys()))
        selected_model = models[selected_model_name]
        
        # Predict button
        if st.button("Predict Heart Disease Risk", type="primary"):
            prediction = selected_model.predict(input_pca)[0]
            probability = selected_model.predict_proba(input_pca)[0, 1]
            
            st.markdown("---")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if prediction == 1:
                    st.markdown(f"""
                        <div class="prediction-card" style="background: linear-gradient(135deg, #ff6b6b 0%, #c92a2a 100%);">
                            <h2>⚠️ High Risk of Heart Disease</h2>
                            <p style="font-size: 3rem; margin: 0;">{probability:.1%}</p>
                            <p>Probability of Heart Disease</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="prediction-card" style="background: linear-gradient(135deg, #51cf66 0%, #2b8a3e 100%);">
                            <h2>✅ Low Risk of Heart Disease</h2>
                            <p style="font-size: 3rem; margin: 0;">{(1-probability):.1%}</p>
                            <p>Probability of No Heart Disease</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.info(f"**Model Used:** {selected_model_name}\n\n**Confidence:** {max(probability, 1-probability):.1%}")
        
        # Feature importance explanation
        with st.expander("ℹ️ Understanding the Features"):
            st.markdown("""
                **Key Risk Factors for Heart Disease:**
                - **Age**: Risk increases with age
                - **Chest Pain Type**: Asymptomatic chest pain is particularly concerning
                - **Blood Pressure**: High resting blood pressure (>140) is a risk factor
                - **Cholesterol**: High cholesterol (>240) increases risk
                - **Exercise Angina**: Chest pain during exercise is a warning sign
                - **ST Depression**: Higher values indicate potential heart issues
                - **Number of Vessels**: More affected vessels indicate more severe disease
            """)
    
    # Feature Analysis Page
    elif page == "📉 Feature Analysis":
        st.header("📉 Feature Impact Analysis")
        
        # Feature importance from Random Forest
        rf_model = models['Random Forest']
        
        # Get feature importance from PCA components
        feature_importance = np.abs(rf_model.feature_importances_)
        
        # Create feature importance plot
        fig = px.bar(
            x=feature_importance,
            y=[f'PC{i+1}' for i in range(len(feature_importance))],
            orientation='h',
            title='Principal Component Importance (Random Forest)',
            labels={'x': 'Importance', 'y': 'Principal Component'},
            color=feature_importance,
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Original feature correlations with target
        st.subheader("Original Feature Correlation with Target")
        correlations = df.corr()['target'].drop('target').sort_values()
        
        fig = px.bar(
            x=correlations.values,
            y=correlations.index,
            orientation='h',
            title='Feature Correlations with Heart Disease',
            labels={'x': 'Correlation with Target', 'y': 'Feature'},
            color=correlations.values,
            color_continuous_scale='RdBu',
            range_color=[-1, 1]
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Interactive feature explorer
        st.subheader("Interactive Feature Explorer")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            feature = st.selectbox("Select Feature to Explore", df.columns.drop('target'))
            plot_type = st.radio("Plot Type", ["Box Plot", "Histogram", "Violin Plot"])
        
        with col2:
            if plot_type == "Box Plot":
                fig = px.box(
                    df, x='target', y=feature,
                    title=f'{feature} Distribution by Heart Disease Status',
                    labels={'target': 'Heart Disease', feature: feature},
                    color='target',
                    color_discrete_sequence=['#00ff87', '#60efff']
                )
            elif plot_type == "Histogram":
                fig = px.histogram(
                    df, x=feature, color='target',
                    title=f'{feature} Distribution by Heart Disease Status',
                    labels={feature: feature, 'target': 'Heart Disease'},
                    color_discrete_sequence=['#00ff87', '#60efff'],
                    barmode='overlay',
                    opacity=0.7
                )
            else:
                fig = px.violin(
                    df, x='target', y=feature,
                    title=f'{feature} Distribution by Heart Disease Status',
                    labels={'target': 'Heart Disease', feature: feature},
                    color='target',
                    color_discrete_sequence=['#00ff87', '#60efff'],
                    box=True
                )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.subheader("Statistical Summary by Target")
        st.dataframe(
            df.groupby('target').describe().round(2),
            use_container_width=True
        )

if __name__ == "__main__":
    main()