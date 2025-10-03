import streamlit as st
import pandas as pd
import numpy as np
from data_loader import DataLoader
from ml_models import ExoplanetMLModels
from exoplanet_classifier import ExoplanetClassifier
from visualizations import ExoplanetVisualizer
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="ExoPlanet AI Classifier",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'data' not in st.session_state:
    st.session_state.data = None
if 'models' not in st.session_state:
    st.session_state.models = None
if 'classifier' not in st.session_state:
    st.session_state.classifier = None

# Title and description
st.title("🪐 ExoPlanet AI Classifier")
st.markdown("""
**Train AI/ML models on NASA's Kepler and TESS datasets to classify exoplanets by type**

This application downloads real data from NASA's Exoplanet Archive and trains machine learning models 
to classify exoplanets into categories like Hot Jupiter, Super-Earth, Neptune-like, and more.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Data Loading & Overview", "Model Training", "Classification Predictions", "Data Visualization", "Model Performance", "Model Comparison"]
)

# Initialize components
@st.cache_resource
def init_components():
    data_loader = DataLoader()
    visualizer = ExoplanetVisualizer()
    return data_loader, visualizer

data_loader, visualizer = init_components()

# Data Loading & Overview Page
if page == "Data Loading & Overview":
    st.header("📊 Data Loading & Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Load NASA Exoplanet Data")
        st.markdown("""
        This section downloads data from:
        - **NASA Exoplanet Archive**: Kepler cumulative table, confirmed planets
        - **TESS Objects of Interest**: Latest TESS discoveries
        - **Planetary Systems Composite**: Combined parameters
        """)
        
        # Data loading options
        data_sources = st.multiselect(
            "Select data sources to load:",
            ["Kepler Confirmed Planets", "Kepler KOI Cumulative", "TESS Objects of Interest", "Planetary Systems"],
            default=["Kepler Confirmed Planets", "TESS Objects of Interest"]
        )
        
        load_limit = st.slider("Maximum records per source", 100, 10000, 2000)
        
    with col2:
        st.subheader("Data Status")
        if st.session_state.data_loaded:
            st.success("✅ Data loaded successfully")
            if st.session_state.data is not None:
                st.metric("Total Records", len(st.session_state.data))
                st.metric("Features", len(st.session_state.data.columns))
        else:
            st.warning("⚠️ No data loaded yet")
    
    if st.button("🚀 Load Data from NASA Archives", type="primary"):
        if not data_sources:
            st.error("Please select at least one data source")
        else:
            with st.spinner("Loading data from NASA Exoplanet Archive..."):
                try:
                    # Load data from selected sources
                    all_data = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, source in enumerate(data_sources):
                        status_text.text(f"Loading {source}...")
                        
                        if source == "Kepler Confirmed Planets":
                            kepler_data = data_loader.load_kepler_confirmed_planets(limit=load_limit)
                            if kepler_data is not None and not kepler_data.empty:
                                kepler_data['data_source'] = 'Kepler_Confirmed'
                                all_data.append(kepler_data)
                        
                        elif source == "Kepler KOI Cumulative":
                            koi_data = data_loader.load_kepler_koi_cumulative(limit=load_limit)
                            if koi_data is not None and not koi_data.empty:
                                koi_data['data_source'] = 'Kepler_KOI'
                                all_data.append(koi_data)
                        
                        elif source == "TESS Objects of Interest":
                            tess_data = data_loader.load_tess_toi(limit=load_limit)
                            if tess_data is not None and not tess_data.empty:
                                tess_data['data_source'] = 'TESS_TOI'
                                all_data.append(tess_data)
                        
                        elif source == "Planetary Systems":
                            ps_data = data_loader.load_planetary_systems(limit=load_limit)
                            if ps_data is not None and not ps_data.empty:
                                ps_data['data_source'] = 'Planetary_Systems'
                                all_data.append(ps_data)
                        
                        progress_bar.progress((i + 1) / len(data_sources))
                    
                    if all_data:
                        # Combine all datasets
                        combined_data = data_loader.combine_datasets(all_data)
                        st.session_state.data = combined_data
                        st.session_state.data_loaded = True
                        
                        status_text.text("Data processing complete!")
                        progress_bar.progress(1.0)
                        
                        st.success(f"✅ Successfully loaded {len(combined_data)} exoplanet records!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to load any data. Please check your connection and try again.")
                        
                except Exception as e:
                    st.error(f"❌ Error loading data: {str(e)}")
                    st.error("Please check your internet connection and try again.")
    
    # Display loaded data
    if st.session_state.data_loaded and st.session_state.data is not None:
        st.subheader("📈 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Exoplanets", len(st.session_state.data))
        with col2:
            st.metric("Data Sources", st.session_state.data['data_source'].nunique())
        with col3:
            st.metric("Features", len(st.session_state.data.columns))
        with col4:
            if 'exoplanet_type' in st.session_state.data.columns:
                st.metric("Planet Types", st.session_state.data['exoplanet_type'].nunique())
        
        # Data preview
        st.subheader("🔍 Data Preview")
        st.dataframe(st.session_state.data.head(20))
        
        # Data source distribution
        if 'data_source' in st.session_state.data.columns:
            st.subheader("📊 Data Source Distribution")
            source_counts = st.session_state.data['data_source'].value_counts()
            fig = px.pie(values=source_counts.values, names=source_counts.index, 
                        title="Records by Data Source")
            st.plotly_chart(fig)

# Model Training Page
elif page == "Model Training":
    st.header("🤖 Model Training")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first from the 'Data Loading & Overview' page.")
    else:
        st.subheader("Configure Model Training")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Selection")
            selected_models = st.multiselect(
                "Choose models to train:",
                ["Random Forest", "XGBoost", "SVM", "Logistic Regression", "Neural Network"],
                default=["Random Forest", "XGBoost"]
            )
            
            test_size = st.slider("Test set size", 0.1, 0.5, 0.2)
            random_state = st.number_input("Random state", 0, 1000, 42)
            
        with col2:
            st.subheader("Feature Engineering")
            feature_scaling = st.checkbox("Apply feature scaling", True)
            handle_missing = st.selectbox(
                "Handle missing values",
                ["Drop rows", "Fill with median", "Fill with mean"]
            )
        
        if st.button("🚀 Train Models", type="primary"):
            if not selected_models:
                st.error("Please select at least one model to train")
            else:
                with st.spinner("Training machine learning models..."):
                    try:
                        # Initialize ML models
                        ml_models = ExoplanetMLModels()
                        
                        # Prepare data for training
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        status_text.text("Preparing data for training...")
                        X, y = ml_models.prepare_data(
                            st.session_state.data,
                            handle_missing=handle_missing,
                            apply_scaling=feature_scaling
                        )
                        progress_bar.progress(0.2)
                        
                        # Train models
                        results = {}
                        for i, model_name in enumerate(selected_models):
                            status_text.text(f"Training {model_name}...")
                            
                            model_results = ml_models.train_model(
                                X, y, 
                                model_type=model_name,
                                test_size=test_size,
                                random_state=random_state
                            )
                            
                            if model_results is not None:
                                results[model_name] = model_results
                            
                            progress_bar.progress(0.2 + (0.8 * (i + 1) / len(selected_models)))
                        
                        if results:
                            st.session_state.models = ml_models
                            st.session_state.models_trained = True
                            
                            # Initialize classifier
                            st.session_state.classifier = ExoplanetClassifier(ml_models)
                            
                            status_text.text("Training complete!")
                            st.success("✅ Models trained successfully!")
                            
                            # Display results
                            st.subheader("📊 Training Results")
                            
                            results_df = pd.DataFrame({
                                'Model': list(results.keys()),
                                'Accuracy': [results[model]['accuracy'] for model in results],
                                'Precision': [results[model]['precision'] for model in results],
                                'Recall': [results[model]['recall'] for model in results],
                                'F1-Score': [results[model]['f1_score'] for model in results]
                            })
                            
                            st.dataframe(results_df)
                            
                            # Best model
                            best_model = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
                            st.success(f"🏆 Best performing model: {best_model}")
                            
                        else:
                            st.error("❌ Failed to train any models successfully")
                            
                    except Exception as e:
                        st.error(f"❌ Error during model training: {str(e)}")
        
        # Model status
        if st.session_state.models_trained:
            st.success("✅ Models are trained and ready for predictions!")

# Classification Predictions Page
elif page == "Classification Predictions":
    st.header("🔮 Classification Predictions")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Model Training' page.")
    else:
        st.subheader("Upload Exoplanet Data for Classification")
        
        # Prediction options
        col1, col2 = st.columns(2)
        with col1:
            use_ensemble = st.checkbox("Use Ensemble Prediction", value=False, 
                                      help="Combine predictions from all trained models for more robust results")
        with col2:
            if use_ensemble:
                ensemble_method = st.selectbox("Ensemble Method", 
                                              ["voting", "weighted"],
                                              help="Voting: majority vote, Weighted: accuracy-weighted average")
        
        # Option 1: Upload CSV file
        st.markdown("### Option 1: Upload CSV File")
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                upload_df = pd.read_csv(uploaded_file)
                st.success(f"✅ File uploaded successfully! {len(upload_df)} records found.")
                st.dataframe(upload_df.head())
                
                if st.button("🔍 Classify Uploaded Data"):
                    with st.spinner("Classifying exoplanets..."):
                        try:
                            if use_ensemble:
                                predictions = st.session_state.models.predict_ensemble(upload_df, method=ensemble_method)
                            else:
                                predictions = st.session_state.classifier.predict_batch(upload_df)
                            
                            # Display results
                            st.subheader("🎯 Classification Results")
                            
                            if use_ensemble:
                                st.info(f"🤖 Using Ensemble ({ensemble_method}) with {predictions.get('num_models', 'all')} models: {', '.join(predictions.get('models_used', []))}")
                            
                            results_df = upload_df.copy()
                            results_df['Predicted_Type'] = predictions['predictions']
                            results_df['Confidence'] = predictions['confidence']
                            
                            st.dataframe(results_df)
                            
                            # Download button for results
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Classification Results (CSV)",
                                data=csv,
                                file_name="exoplanet_classifications.csv",
                                mime="text/csv"
                            )
                            
                            # Summary statistics
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("📊 Prediction Summary")
                                pred_counts = pd.Series(predictions['predictions']).value_counts()
                                st.dataframe(pred_counts)
                            
                            with col2:
                                st.subheader("🎯 Confidence Distribution")
                                fig = px.histogram(predictions['confidence'], 
                                                 title="Prediction Confidence Distribution")
                                st.plotly_chart(fig)
                                
                        except Exception as e:
                            st.error(f"❌ Error during classification: {str(e)}")
                            
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
        
        # Option 2: Manual input
        st.markdown("### Option 2: Manual Input")
        with st.form("manual_input"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                planet_radius = st.number_input("Planet Radius (Earth radii)", 0.1, 50.0, 1.0)
                planet_mass = st.number_input("Planet Mass (Earth masses)", 0.1, 1000.0, 1.0)
                orbital_period = st.number_input("Orbital Period (days)", 0.1, 10000.0, 365.0)
                
            with col2:
                equilibrium_temp = st.number_input("Equilibrium Temperature (K)", 100, 3000, 300)
                stellar_radius = st.number_input("Stellar Radius (Solar radii)", 0.1, 10.0, 1.0)
                stellar_mass = st.number_input("Stellar Mass (Solar masses)", 0.1, 5.0, 1.0)
                
            with col3:
                semi_major_axis = st.number_input("Semi-major Axis (AU)", 0.01, 100.0, 1.0)
                eccentricity = st.number_input("Eccentricity", 0.0, 0.99, 0.0)
                stellar_temp = st.number_input("Stellar Temperature (K)", 2000, 10000, 5778)
            
            submitted = st.form_submit_button("🔍 Classify This Exoplanet")
            
            if submitted:
                # Create input data
                input_data = pd.DataFrame({
                    'pl_rade': [planet_radius],
                    'pl_masse': [planet_mass],
                    'pl_orbper': [orbital_period],
                    'pl_eqt': [equilibrium_temp],
                    'st_rad': [stellar_radius],
                    'st_mass': [stellar_mass],
                    'pl_orbsmax': [semi_major_axis],
                    'pl_orbeccen': [eccentricity],
                    'st_teff': [stellar_temp]
                })
                
                try:
                    with st.spinner("Classifying exoplanet..."):
                        prediction = st.session_state.classifier.predict_single(input_data)
                        
                        st.success("✅ Classification Complete!")
                        
                        # Display result with enhanced formatting
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("🪐 Predicted Type", prediction['prediction'])
                        with col2:
                            confidence_pct = f"{prediction['confidence']:.1%}"
                            st.metric("🎯 Confidence", confidence_pct)
                        with col3:
                            st.metric("🤖 Model Used", prediction['model_used'])
                        
                        # Additional insights
                        st.subheader("🔬 Classification Insights")
                        st.info(f"This exoplanet is classified as **{prediction['prediction']}** with {confidence_pct} confidence.")
                        
                        if 'feature_importance' in prediction:
                            st.subheader("📊 Feature Importance")
                            importance_df = pd.DataFrame({
                                'Feature': list(prediction['feature_importance'].keys()),
                                'Importance': list(prediction['feature_importance'].values())
                            }).sort_values('Importance', ascending=False)
                            
                            fig = px.bar(importance_df, x='Importance', y='Feature', 
                                        title="Feature Importance for This Prediction")
                            st.plotly_chart(fig)
                            
                except Exception as e:
                    st.error(f"❌ Error during classification: {str(e)}")

# Data Visualization Page
elif page == "Data Visualization":
    st.header("📊 Data Visualization")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first from the 'Data Loading & Overview' page.")
    else:
        data = st.session_state.data
        
        st.subheader("🌟 Dataset Statistics Dashboard")
        
        # Create visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Planet radius distribution
            if 'pl_rade' in data.columns:
                st.subheader("🪐 Planet Radius Distribution")
                fig = visualizer.create_feature_distribution(data, 'pl_rade', 'Planet Radius (Earth Radii)')
                st.plotly_chart(fig)
            
            # Orbital period distribution
            if 'pl_orbper' in data.columns:
                st.subheader("🔄 Orbital Period Distribution")
                fig = visualizer.create_feature_distribution(data, 'pl_orbper', 'Orbital Period (days)')
                st.plotly_chart(fig)
        
        with col2:
            # Planet mass distribution
            if 'pl_masse' in data.columns:
                st.subheader("⚖️ Planet Mass Distribution")
                fig = visualizer.create_feature_distribution(data, 'pl_masse', 'Planet Mass (Earth Masses)')
                st.plotly_chart(fig)
            
            # Equilibrium temperature distribution
            if 'pl_eqt' in data.columns:
                st.subheader("🌡️ Temperature Distribution")
                fig = visualizer.create_feature_distribution(data, 'pl_eqt', 'Equilibrium Temperature (K)')
                st.plotly_chart(fig)
        
        # Planet type distribution (if available)
        if 'exoplanet_type' in data.columns:
            st.subheader("🏷️ Exoplanet Type Distribution")
            fig = visualizer.create_planet_type_distribution(data)
            st.plotly_chart(fig)
        
        # Correlation heatmap
        st.subheader("🔥 Feature Correlation Heatmap")
        fig = visualizer.create_correlation_heatmap(data)
        st.plotly_chart(fig)
        
        # Mass vs Radius scatter plot
        if 'pl_rade' in data.columns and 'pl_masse' in data.columns:
            st.subheader("📈 Mass vs Radius Relationship")
            fig = visualizer.create_mass_radius_plot(data)
            st.plotly_chart(fig)

# Model Performance Page
elif page == "Model Performance":
    st.header("📈 Model Performance")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Model Training' page.")
    else:
        st.subheader("🎯 Model Performance Metrics")
        
        models = st.session_state.models
        
        # Get model performance data
        try:
            performance_data = models.get_model_performance()
            
            if performance_data:
                # Performance metrics table
                st.subheader("📊 Performance Summary")
                
                metrics_df = pd.DataFrame({
                    'Model': list(performance_data.keys()),
                    'Accuracy': [performance_data[model]['accuracy'] for model in performance_data],
                    'Precision': [performance_data[model]['precision'] for model in performance_data],
                    'Recall': [performance_data[model]['recall'] for model in performance_data],
                    'F1-Score': [performance_data[model]['f1_score'] for model in performance_data]
                })
                
                st.dataframe(metrics_df)
                
                # Performance comparison chart
                st.subheader("📈 Performance Comparison")
                fig = visualizer.create_model_performance_chart(metrics_df)
                st.plotly_chart(fig)
                
                # Confusion matrices
                st.subheader("🎯 Confusion Matrices")
                
                selected_model = st.selectbox("Select model for detailed analysis:", 
                                            list(performance_data.keys()))
                
                if selected_model in performance_data and 'confusion_matrix' in performance_data[selected_model]:
                    cm = performance_data[selected_model]['confusion_matrix']
                    fig = visualizer.create_confusion_matrix(cm, selected_model)
                    st.plotly_chart(fig)
                
                # Feature importance (if available)
                if 'feature_importance' in performance_data[selected_model]:
                    st.subheader("🔍 Feature Importance")
                    importance_data = performance_data[selected_model]['feature_importance']
                    fig = visualizer.create_feature_importance_plot(importance_data, selected_model)
                    st.plotly_chart(fig)
                
                # Model comparison recommendations
                st.subheader("💡 Recommendations")
                best_model = metrics_df.loc[metrics_df['Accuracy'].idxmax(), 'Model']
                best_accuracy = metrics_df['Accuracy'].max()
                
                st.success(f"🏆 **Best Overall Model**: {best_model} (Accuracy: {best_accuracy:.3f})")
                
                # Additional insights
                st.info("""
                **Model Selection Guidelines:**
                - **Random Forest**: Good for interpretability and handling mixed data types
                - **XGBoost**: Often highest performance, good with large datasets
                - **SVM**: Effective for high-dimensional data
                - **Logistic Regression**: Fast, interpretable baseline model
                """)
            
            else:
                st.error("❌ No performance data available. Please retrain the models.")
                
        except Exception as e:
            st.error(f"❌ Error retrieving model performance: {str(e)}")

# Model Comparison Page
elif page == "Model Comparison":
    st.header("⚖️ Model Comparison & Benchmarking")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first from the 'Model Training' page.")
    else:
        st.subheader("Comprehensive Algorithm Comparison")
        
        try:
            models = st.session_state.models
            performance_data = models.get_model_performance()
            
            if performance_data:
                # Create comprehensive comparison table
                st.subheader("📊 Detailed Performance Metrics")
                
                metrics_df = pd.DataFrame({
                    'Model': list(performance_data.keys()),
                    'Accuracy': [performance_data[model]['accuracy'] for model in performance_data],
                    'Precision': [performance_data[model]['precision'] for model in performance_data],
                    'Recall': [performance_data[model]['recall'] for model in performance_data],
                    'F1-Score': [performance_data[model]['f1_score'] for model in performance_data],
                    'CV Mean': [performance_data[model]['cv_mean'] for model in performance_data],
                    'CV Std': [performance_data[model]['cv_std'] for model in performance_data]
                })
                
                # Style the dataframe
                styled_df = metrics_df.style.background_gradient(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'], cmap='RdYlGn')
                st.dataframe(styled_df)
                
                # Side-by-side comparison charts
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📈 Accuracy Comparison")
                    fig = px.bar(metrics_df, x='Model', y='Accuracy', 
                                title="Model Accuracy Comparison",
                                color='Accuracy',
                                color_continuous_scale='viridis')
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.subheader("🎯 F1-Score Comparison")
                    fig = px.bar(metrics_df, x='Model', y='F1-Score',
                                title="F1-Score Comparison",
                                color='F1-Score',
                                color_continuous_scale='plasma')
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Radar chart for multi-metric comparison
                st.subheader("🕸️ Multi-Metric Radar Chart")
                
                fig = go.Figure()
                
                for model in metrics_df['Model']:
                    model_data = metrics_df[metrics_df['Model'] == model].iloc[0]
                    fig.add_trace(go.Scatterpolar(
                        r=[model_data['Accuracy'], model_data['Precision'], 
                           model_data['Recall'], model_data['F1-Score']],
                        theta=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                        fill='toself',
                        name=model
                    ))
                
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                    title="Comprehensive Model Performance Comparison"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Cross-validation analysis
                st.subheader("📉 Cross-Validation Stability")
                
                fig = px.bar(metrics_df, x='Model', y='CV Mean',
                            error_y='CV Std',
                            title="Cross-Validation Performance (with std deviation)",
                            labels={'CV Mean': 'Mean CV Accuracy'})
                st.plotly_chart(fig, use_container_width=True)
                
                # Statistical comparison
                st.subheader("📊 Statistical Summary")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    best_accuracy_model = metrics_df.loc[metrics_df['Accuracy'].idxmax(), 'Model']
                    st.metric("🏆 Best Accuracy", best_accuracy_model, 
                             f"{metrics_df['Accuracy'].max():.3f}")
                
                with col2:
                    best_f1_model = metrics_df.loc[metrics_df['F1-Score'].idxmax(), 'Model']
                    st.metric("🎯 Best F1-Score", best_f1_model,
                             f"{metrics_df['F1-Score'].max():.3f}")
                
                with col3:
                    most_stable_model = metrics_df.loc[metrics_df['CV Std'].idxmin(), 'Model']
                    st.metric("⚡ Most Stable", most_stable_model,
                             f"σ={metrics_df['CV Std'].min():.3f}")
                
                # Recommendations
                st.subheader("💡 Model Selection Recommendations")
                
                best_model = metrics_df.loc[metrics_df['Accuracy'].idxmax(), 'Model']
                best_accuracy = metrics_df['Accuracy'].max()
                
                st.success(f"**Recommended Model for Production**: {best_model}")
                
                st.markdown(f"""
                **Reasoning:**
                - Highest accuracy: {best_accuracy:.1%}
                - Strong performance across all metrics
                
                **When to Use Different Models:**
                - **Random Forest**: Best for interpretability, feature importance analysis
                - **XGBoost**: Often highest performance, handles complex patterns
                - **Neural Network**: Best for large datasets, non-linear patterns
                - **SVM**: Effective for high-dimensional spaces, small to medium datasets
                - **Logistic Regression**: Fast baseline, highly interpretable
                - **Ensemble**: Maximum robustness, combines strengths of all models
                """)
                
                # Pairwise comparison
                st.subheader("🔄 Pairwise Model Comparison")
                
                col1, col2 = st.columns(2)
                with col1:
                    model1 = st.selectbox("Select First Model", list(performance_data.keys()), key="model1")
                with col2:
                    model2 = st.selectbox("Select Second Model", list(performance_data.keys()), key="model2")
                
                if model1 != model2:
                    model1_data = metrics_df[metrics_df['Model'] == model1].iloc[0]
                    model2_data = metrics_df[metrics_df['Model'] == model2].iloc[0]
                    
                    comparison_data = pd.DataFrame({
                        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                        model1: [model1_data['Accuracy'], model1_data['Precision'], 
                                model1_data['Recall'], model1_data['F1-Score']],
                        model2: [model2_data['Accuracy'], model2_data['Precision'],
                                model2_data['Recall'], model2_data['F1-Score']]
                    })
                    
                    fig = px.bar(comparison_data, x='Metric', y=[model1, model2],
                                barmode='group',
                                title=f"{model1} vs {model2}")
                    st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error("❌ No performance data available.")
                
        except Exception as e:
            st.error(f"❌ Error in model comparison: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
**ExoPlanet AI Classifier** | Powered by NASA Exoplanet Archive Data  
🔬 Training AI models on real astronomical data from Kepler and TESS missions
""")
