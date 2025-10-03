# ExoPlanet AI Classifier

## Overview

The ExoPlanet AI Classifier is a Streamlit-based machine learning application that analyzes and classifies exoplanets using real data from NASA's Exoplanet Archive (Kepler and TESS missions). The system trains multiple ML models to categorize exoplanets into distinct types (Earth-like, Super-Earth, Neptune-like, Hot Neptune, Jupiter-like, Hot Jupiter, and Giant Planet) based on their physical characteristics.

The application provides an end-to-end pipeline for:
- Fetching real-time exoplanet data from NASA's TAP service
- Training and comparing multiple machine learning models
- Making classification predictions on new exoplanet observations
- Visualizing data distributions and model performance metrics

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Framework: Streamlit**
- **Decision**: Use Streamlit for the web interface
- **Rationale**: Streamlit provides rapid development of data science applications with minimal frontend code, built-in state management, and native support for data visualization libraries
- **Architecture Pattern**: Multi-page application with session state management
- **Pages**: 
  - Data Loading & Overview
  - Model Training
  - Classification Predictions
  - Data Visualization
  - Model Performance
  - Model Comparison

**State Management**:
- **Decision**: Use Streamlit's session state for maintaining application state
- **Rationale**: Prevents re-initialization of expensive operations (data loading, model training) across page interactions
- **Key State Variables**: `data_loaded`, `models_trained`, `data`, `models`, `classifier`

**Caching Strategy**:
- **Decision**: Use `@st.cache_resource` decorator for component initialization
- **Rationale**: Ensures singleton pattern for data loaders and model objects, improving performance by preventing redundant instantiation

### Backend Architecture

**Core Components**:

1. **DataLoader** (`data_loader.py`)
   - **Purpose**: Handles all interactions with NASA Exoplanet Archive API
   - **API Integration**: TAP (Table Access Protocol) service for querying exoplanet databases
   - **Design Pattern**: Session-based HTTP client with error handling and data validation
   - **Functionality**: 
     - Query execution with configurable formats and timeouts
     - Kepler confirmed planets data retrieval
     - CSV parsing and DataFrame conversion

2. **ExoplanetMLModels** (`ml_models.py`)
   - **Purpose**: Centralized machine learning model management
   - **Design Pattern**: Model factory pattern with standardized training/prediction interface
   - **Supported Algorithms**:
     - Random Forest Classifier (scikit-learn)
     - Support Vector Machine (scikit-learn)
     - Logistic Regression (scikit-learn)
     - XGBoost Classifier (optional, with graceful degradation)
     - Neural Networks (TensorFlow/Keras, optional)
   - **Feature Engineering**: 
     - StandardScaler for feature normalization
     - LabelEncoder for target variable encoding
     - Configurable missing data handling strategies
   - **Model Persistence**: joblib for model serialization

3. **ExoplanetClassifier** (`exoplanet_classifier.py`)
   - **Purpose**: High-level classification interface abstracting ML complexity
   - **Design Pattern**: Facade pattern wrapping ML model operations
   - **Classification Types**: Supports 7 exoplanet categories
   - **Prediction Modes**: Single and batch prediction capabilities
   - **Output**: Structured prediction results with confidence scores and classification insights

4. **ExoplanetVisualizer** (`visualizations.py`)
   - **Purpose**: Data visualization and model performance analysis
   - **Libraries**: Plotly (interactive charts), Seaborn/Matplotlib (statistical plots)
   - **Visualizations**:
     - Feature distribution histograms
     - Statistical annotations (mean, median)
     - Model performance metrics
     - Confusion matrices
   - **Error Handling**: Graceful degradation with informative error plots

**Data Processing Pipeline**:
1. Data acquisition from NASA API
2. Data cleaning and preprocessing (handling missing values, outliers, infinite values)
3. Feature scaling and encoding
4. Model training with train-test split
5. Cross-validation and performance evaluation
6. Prediction generation with confidence scoring

### Machine Learning Strategy

**Multi-Model Approach**:
- **Decision**: Support multiple ML algorithms with user-selectable preferences
- **Rationale**: Different algorithms excel with different data characteristics; allows performance comparison and ensemble potential
- **Graceful Degradation**: Optional dependencies (XGBoost, TensorFlow) with fallback to core scikit-learn models

**Model Evaluation**:
- **Metrics**: Accuracy, Precision, Recall, F1-score, Confusion Matrix
- **Validation**: Cross-validation scoring for robust performance estimates
- **Comparison**: Side-by-side model performance analysis

**Feature Preprocessing**:
- **Scaling**: StandardScaler for normalization (critical for SVM and Neural Networks)
- **Encoding**: LabelEncoder for categorical target variables
- **Missing Data**: Configurable strategies (median imputation, removal, etc.)

## External Dependencies

### Third-Party APIs

**NASA Exoplanet Archive TAP Service**
- **Endpoint**: `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- **Protocol**: Table Access Protocol (TAP) with SQL-like queries
- **Data Format**: CSV response format
- **Authentication**: None (public API)
- **Rate Limiting**: Handled via session-based requests with timeout configuration
- **Data Sources**: Kepler mission confirmed planets, TESS observations

### Python Libraries

**Core Data Science Stack**:
- **pandas**: DataFrame operations and data manipulation
- **numpy**: Numerical computing and array operations
- **scikit-learn**: Machine learning algorithms, preprocessing, and evaluation metrics
- **requests**: HTTP client for API interactions

**Visualization**:
- **plotly**: Interactive web-based visualizations (primary)
- **matplotlib/seaborn**: Statistical plotting (supplementary)

**Web Framework**:
- **streamlit**: Web application framework with built-in state management

**Optional ML Libraries** (with fallback handling):
- **xgboost**: Gradient boosting classifier (graceful degradation if unavailable)
- **tensorflow/keras**: Deep learning neural networks (disabled if unavailable)

**Model Persistence**:
- **joblib**: Model serialization and deserialization

**Data Parsing**:
- **io.StringIO**: In-memory CSV parsing from API responses
- **urllib.parse**: URL encoding for API queries

### Database/Storage

**Current Implementation**: 
- No persistent database (in-memory data processing)
- Session-based state management via Streamlit

**Potential Future Integration**:
- Local caching of NASA API responses
- Model versioning and persistence layer
- Historical prediction tracking