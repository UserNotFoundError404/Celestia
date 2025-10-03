import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import streamlit as st
from typing import Dict, Any, Tuple, Optional
import joblib
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    st.warning("XGBoost not available. Using alternative models.")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel('ERROR')
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow not available. Neural Network models disabled.")

class ExoplanetMLModels:
    """
    Machine Learning models for exoplanet classification
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        self.target_classes = []
        self.trained_models = {}
        
    def prepare_data(self, df: pd.DataFrame, target_column: str = 'exoplanet_type', 
                    handle_missing: str = 'Fill with median', apply_scaling: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for machine learning
        """
        if df is None or df.empty:
            raise ValueError("Empty DataFrame provided")
        
        # Select numerical features for training
        feature_columns = [
            'pl_rade', 'pl_masse', 'pl_orbper', 'pl_eqt',
            'st_rad', 'st_mass', 'st_teff',
            'pl_orbsmax', 'pl_orbeccen'
        ]
        
        # Filter columns that exist in the dataframe
        available_features = [col for col in feature_columns if col in df.columns]
        
        if not available_features:
            raise ValueError("No suitable features found for training")
        
        # Extract features and target
        X = df[available_features].copy()
        
        # Handle target variable
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")
        
        y = df[target_column].copy()
        
        # Remove rows where target is missing or 'Unknown'
        valid_mask = (y.notna()) & (y != 'Unknown') & (y != '')
        X = X[valid_mask]
        y = y[valid_mask]
        
        if len(X) == 0:
            raise ValueError("No valid training samples after filtering")
        
        # Handle missing values
        if handle_missing == 'Drop rows':
            # Drop rows with any missing values
            complete_mask = X.notna().all(axis=1)
            X = X[complete_mask]
            y = y[complete_mask]
        elif handle_missing == 'Fill with median':
            X = X.fillna(X.median())
        elif handle_missing == 'Fill with mean':
            X = X.fillna(X.mean())
        
        # Fill any remaining NaN values with 0
        X = X.fillna(0)
        
        # Apply feature scaling
        if apply_scaling:
            X_scaled = self.scaler.fit_transform(X)
            X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        y = pd.Series(y_encoded, index=y.index)
        
        # Store feature names and target classes
        self.feature_names = list(X.columns)
        self.target_classes = list(self.label_encoder.classes_)
        
        return X, y
    
    def _create_neural_network(self, input_dim: int, num_classes: int) -> Any:
        """
        Create a neural network model for classification
        """
        if not TENSORFLOW_AVAILABLE:
            raise ValueError("TensorFlow not available")
        
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_dim,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, X: pd.DataFrame, y: pd.Series, model_type: str = 'Random Forest',
                   test_size: float = 0.2, random_state: int = 42) -> Optional[Dict[str, Any]]:
        """
        Train a machine learning model
        """
        try:
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            # Initialize model based on type
            if model_type == 'Random Forest':
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=random_state,
                    n_jobs=-1
                )
            elif model_type == 'XGBoost' and XGBOOST_AVAILABLE:
                model = XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    random_state=random_state,
                    eval_metric='mlogloss'
                )
            elif model_type == 'SVM':
                model = SVC(
                    kernel='rbf',
                    C=1.0,
                    random_state=random_state,
                    probability=True
                )
            elif model_type == 'Logistic Regression':
                model = LogisticRegression(
                    random_state=random_state,
                    max_iter=1000,
                    multi_class='ovr'
                )
            elif model_type == 'Neural Network' and TENSORFLOW_AVAILABLE:
                # Neural network requires different training approach
                model = self._create_neural_network(
                    input_dim=X_train.shape[1],
                    num_classes=len(self.target_classes)
                )
                
                # Train neural network
                np.random.seed(random_state)
                tf.random.set_seed(random_state)
                
                history = model.fit(
                    X_train.values, y_train.values,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=0
                )
                
                # Make predictions for neural network
                y_pred_proba = model.predict(X_test.values, verbose=0)
                y_pred = np.argmax(y_pred_proba, axis=1)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                cm = confusion_matrix(y_test, y_pred)
                
                # Feature importance not available for neural networks
                feature_importance = None
                
                # Store results and return early for neural network
                results = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'confusion_matrix': cm,
                    'feature_importance': feature_importance,
                    'cv_mean': accuracy,
                    'cv_std': 0.0,
                    'test_predictions': y_pred,
                    'test_probabilities': y_pred_proba,
                    'test_actual': y_test,
                    'classification_report': classification_report(y_test, y_pred, target_names=self.target_classes, output_dict=True)
                }
                
                self.trained_models[model_type] = {
                    'model': model,
                    'scaler': self.scaler,
                    'label_encoder': self.label_encoder,
                    'feature_names': self.feature_names,
                    'results': results
                }
                
                return results
            else:
                if model_type == 'XGBoost' and not XGBOOST_AVAILABLE:
                    st.warning(f"XGBoost not available, using Random Forest instead")
                    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
                elif model_type == 'Neural Network' and not TENSORFLOW_AVAILABLE:
                    st.warning(f"TensorFlow not available, using Random Forest instead")
                    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
                else:
                    raise ValueError(f"Unknown model type: {model_type}")
            
            # Train the model (for sklearn models)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Feature importance (if available)
            feature_importance = None
            if hasattr(model, 'feature_importances_'):
                feature_importance = dict(zip(self.feature_names, model.feature_importances_))
            elif hasattr(model, 'coef_'):
                # For linear models, use absolute values of coefficients
                if model.coef_.ndim == 1:
                    feature_importance = dict(zip(self.feature_names, np.abs(model.coef_)))
                else:
                    feature_importance = dict(zip(self.feature_names, np.mean(np.abs(model.coef_), axis=0)))
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
            
            results = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': cm,
                'feature_importance': feature_importance,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_predictions': y_pred,
                'test_probabilities': y_pred_proba,
                'test_actual': y_test,
                'classification_report': classification_report(y_test, y_pred, target_names=self.target_classes, output_dict=True)
            }
            
            # Store the trained model with results
            self.trained_models[model_type] = {
                'model': model,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names,
                'results': results
            }
            
            return results
            
        except Exception as e:
            st.error(f"Error training {model_type} model: {str(e)}")
            return None
    
    def get_model_performance(self) -> Dict[str, Dict[str, Any]]:
        """
        Get performance metrics for all trained models
        """
        performance = {}
        
        for model_name, model_data in self.trained_models.items():
            if 'results' in model_data:
                results = model_data['results']
                performance[model_name] = {
                    'accuracy': results['accuracy'],
                    'precision': results['precision'],
                    'recall': results['recall'],
                    'f1_score': results['f1_score'],
                    'confusion_matrix': results['confusion_matrix'],
                    'feature_importance': results.get('feature_importance', {}),
                    'cv_mean': results['cv_mean'],
                    'cv_std': results['cv_std']
                }
        
        return performance
    
    def predict_single(self, X: pd.DataFrame, model_type: str = None) -> Dict[str, Any]:
        """
        Make prediction for a single sample
        """
        if not self.trained_models:
            raise ValueError("No trained models available")
        
        # Use best model if not specified
        if model_type is None or model_type not in self.trained_models:
            model_type = list(self.trained_models.keys())[0]
        
        model_data = self.trained_models[model_type]
        model = model_data['model']
        
        # Prepare input data
        X_processed = self._prepare_input(X)
        
        # Check if this is a neural network model
        is_nn = model_type == 'Neural Network' or (hasattr(model, '__class__') and 'keras' in str(type(model)).lower())
        
        if is_nn:
            # For neural networks, predict returns probabilities directly
            prediction_proba = model.predict(X_processed.values, verbose=0)[0]
            prediction = np.argmax(prediction_proba)
        else:
            # For sklearn models
            prediction = model.predict(X_processed)[0]
            prediction_proba = model.predict_proba(X_processed)[0] if hasattr(model, 'predict_proba') else None
        
        # Convert back to original labels
        predicted_class = self.label_encoder.inverse_transform([prediction])[0]
        confidence = np.max(prediction_proba) if prediction_proba is not None else 0.0
        
        result = {
            'prediction': predicted_class,
            'confidence': confidence,
            'model_used': model_type,
            'probabilities': dict(zip(self.target_classes, prediction_proba)) if prediction_proba is not None else {}
        }
        
        # Add feature importance if available
        if 'feature_importance' in model_data.get('results', {}):
            result['feature_importance'] = model_data['results']['feature_importance']
        
        return result
    
    def predict_batch(self, X: pd.DataFrame, model_type: str = None) -> Dict[str, Any]:
        """
        Make predictions for multiple samples
        """
        if not self.trained_models:
            raise ValueError("No trained models available")
        
        # Use best model if not specified
        if model_type is None or model_type not in self.trained_models:
            model_type = list(self.trained_models.keys())[0]
        
        model_data = self.trained_models[model_type]
        model = model_data['model']
        
        # Prepare input data
        X_processed = self._prepare_input(X)
        
        # Check if this is a neural network model
        is_nn = model_type == 'Neural Network' or (hasattr(model, '__class__') and 'keras' in str(type(model)).lower())
        
        if is_nn:
            # For neural networks, predict returns probabilities directly
            predictions_proba = model.predict(X_processed.values, verbose=0)
            predictions = np.argmax(predictions_proba, axis=1)
        else:
            # For sklearn models
            predictions = model.predict(X_processed)
            predictions_proba = model.predict_proba(X_processed) if hasattr(model, 'predict_proba') else None
        
        # Convert back to original labels
        predicted_classes = self.label_encoder.inverse_transform(predictions)
        confidences = np.max(predictions_proba, axis=1) if predictions_proba is not None else np.zeros(len(predictions))
        
        result = {
            'predictions': predicted_classes,
            'confidence': confidences,
            'model_used': model_type,
            'raw_predictions': predictions
        }
        
        return result
    
    def _prepare_input(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare input data for prediction (same preprocessing as training)
        """
        # Select only the features used during training
        X_features = X[self.feature_names].copy()
        
        # Fill missing values with median (same as training)
        X_features = X_features.fillna(X_features.median())
        X_features = X_features.fillna(0)  # Fill any remaining NaN with 0
        
        # Apply the same scaling used during training
        X_scaled = self.scaler.transform(X_features)
        X_processed = pd.DataFrame(X_scaled, columns=self.feature_names)
        
        return X_processed
    
    def predict_ensemble(self, X: pd.DataFrame, method: str = 'voting') -> Dict[str, Any]:
        """
        Make ensemble predictions using multiple trained models
        
        Args:
            X: Input data
            method: 'voting' for majority vote, 'weighted' for weighted by accuracy
        """
        if len(self.trained_models) < 2:
            raise ValueError("Need at least 2 trained models for ensemble prediction")
        
        # Prepare input data
        X_processed = self._prepare_input(X)
        
        # Collect predictions from all models
        all_predictions = []
        all_probabilities = []
        model_weights = []
        
        for model_name, model_data in self.trained_models.items():
            model = model_data['model']
            
            # Check if this is a neural network
            is_nn = model_name == 'Neural Network' or (hasattr(model, '__class__') and 'keras' in str(type(model)).lower())
            
            if is_nn:
                # Neural network predictions
                proba = model.predict(X_processed.values, verbose=0)
                pred = np.argmax(proba, axis=1)
            else:
                # Sklearn model predictions
                pred = model.predict(X_processed)
                proba = model.predict_proba(X_processed) if hasattr(model, 'predict_proba') else None
            
            all_predictions.append(pred)
            if proba is not None:
                all_probabilities.append(proba)
            
            # Get model accuracy for weighting
            if 'results' in model_data and 'accuracy' in model_data['results']:
                model_weights.append(model_data['results']['accuracy'])
            else:
                model_weights.append(1.0)  # Default weight
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)  # shape: (n_models, n_samples)
        
        if method == 'voting':
            # Majority voting
            from scipy import stats
            ensemble_predictions = stats.mode(all_predictions, axis=0, keepdims=True)[0][0]
        elif method == 'weighted':
            # Weighted voting based on model accuracy
            model_weights = np.array(model_weights)
            model_weights = model_weights / model_weights.sum()  # Normalize weights
            
            # Weight the predictions
            if len(all_probabilities) > 0:
                # Average probabilities weighted by model accuracy
                weighted_proba = np.average(all_probabilities, axis=0, weights=model_weights[:len(all_probabilities)])
                ensemble_predictions = np.argmax(weighted_proba, axis=1)
                ensemble_confidences = np.max(weighted_proba, axis=1)
            else:
                # Fallback to majority voting if no probabilities
                from scipy import stats
                ensemble_predictions = stats.mode(all_predictions, axis=0, keepdims=True)[0][0]
                ensemble_confidences = np.ones(len(ensemble_predictions))
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        # Convert to original labels
        predicted_classes = self.label_encoder.inverse_transform(ensemble_predictions)
        
        # Calculate confidence
        if method == 'voting':
            # Confidence is the proportion of models that agree
            confidences = np.array([
                np.sum(all_predictions[:, i] == ensemble_predictions[i]) / len(self.trained_models)
                for i in range(len(ensemble_predictions))
            ])
        else:
            confidences = ensemble_confidences
        
        result = {
            'predictions': predicted_classes,
            'confidence': confidences,
            'model_used': f'Ensemble ({method})',
            'num_models': len(self.trained_models),
            'models_used': list(self.trained_models.keys())
        }
        
        return result
    
    def save_models(self, filepath: str) -> bool:
        """
        Save trained models to file
        """
        try:
            model_data = {
                'trained_models': self.trained_models,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names,
                'target_classes': self.target_classes
            }
            joblib.dump(model_data, filepath)
            return True
        except Exception as e:
            st.error(f"Error saving models: {str(e)}")
            return False
    
    def load_models(self, filepath: str) -> bool:
        """
        Load trained models from file
        """
        try:
            model_data = joblib.load(filepath)
            self.trained_models = model_data['trained_models']
            self.scaler = model_data['scaler']
            self.label_encoder = model_data['label_encoder']
            self.feature_names = model_data['feature_names']
            self.target_classes = model_data['target_classes']
            return True
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return False
