import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, Any, List, Optional
import seaborn as sns
import matplotlib.pyplot as plt

class ExoplanetVisualizer:
    """
    Visualization tools for exoplanet data and model results
    """
    
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        
    def create_feature_distribution(self, df: pd.DataFrame, column: str, title: str) -> go.Figure:
        """
        Create distribution plot for a feature
        """
        try:
            if column not in df.columns:
                return self._create_error_plot(f"Column '{column}' not found")
            
            # Remove infinite and null values
            data = df[column].replace([np.inf, -np.inf], np.nan).dropna()
            
            if len(data) == 0:
                return self._create_error_plot(f"No valid data for '{column}'")
            
            # Create histogram
            fig = px.histogram(
                data, 
                title=title,
                nbins=50,
                color_discrete_sequence=['#1f77b4']
            )
            
            fig.update_layout(
                xaxis_title=column,
                yaxis_title="Count",
                showlegend=False,
                height=400
            )
            
            # Add statistical annotations
            mean_val = data.mean()
            median_val = data.median()
            
            fig.add_vline(x=mean_val, line_dash="dash", line_color="red", 
                         annotation_text=f"Mean: {mean_val:.2f}")
            fig.add_vline(x=median_val, line_dash="dash", line_color="green",
                         annotation_text=f"Median: {median_val:.2f}")
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating distribution: {str(e)}")
    
    def create_planet_type_distribution(self, df: pd.DataFrame) -> go.Figure:
        """
        Create pie chart for exoplanet type distribution
        """
        try:
            if 'exoplanet_type' not in df.columns:
                return self._create_error_plot("No exoplanet_type column found")
            
            type_counts = df['exoplanet_type'].value_counts()
            
            if len(type_counts) == 0:
                return self._create_error_plot("No exoplanet type data available")
            
            fig = px.pie(
                values=type_counts.values,
                names=type_counts.index,
                title="Distribution of Exoplanet Types",
                color_discrete_sequence=self.color_palette
            )
            
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=500)
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating type distribution: {str(e)}")
    
    def create_correlation_heatmap(self, df: pd.DataFrame) -> go.Figure:
        """
        Create correlation heatmap for numerical features
        """
        try:
            # Select numerical columns
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            
            if len(numerical_cols) < 2:
                return self._create_error_plot("Not enough numerical columns for correlation")
            
            # Calculate correlation matrix
            corr_matrix = df[numerical_cols].corr()
            
            # Create heatmap
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale='RdBu',
                zmid=0,
                text=np.round(corr_matrix.values, 2),
                texttemplate="%{text}",
                textfont={"size": 10},
                hoverongaps=False
            ))
            
            fig.update_layout(
                title="Feature Correlation Heatmap",
                height=600,
                width=800
            )
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating correlation heatmap: {str(e)}")
    
    def create_mass_radius_plot(self, df: pd.DataFrame) -> go.Figure:
        """
        Create mass vs radius scatter plot
        """
        try:
            if 'pl_rade' not in df.columns or 'pl_masse' not in df.columns:
                return self._create_error_plot("Missing pl_rade or pl_masse columns")
            
            # Filter out invalid data
            valid_data = df[(df['pl_rade'].notna()) & (df['pl_masse'].notna()) & 
                           (df['pl_rade'] > 0) & (df['pl_masse'] > 0)]
            
            if len(valid_data) == 0:
                return self._create_error_plot("No valid mass-radius data available")
            
            # Create scatter plot
            color_col = 'exoplanet_type' if 'exoplanet_type' in valid_data.columns else None
            
            fig = px.scatter(
                valid_data,
                x='pl_rade',
                y='pl_masse',
                color=color_col,
                title="Exoplanet Mass vs Radius",
                labels={
                    'pl_rade': 'Planet Radius (Earth Radii)',
                    'pl_masse': 'Planet Mass (Earth Masses)'
                },
                hover_data=['pl_orbper', 'pl_eqt'] if 'pl_orbper' in valid_data.columns else None,
                log_x=True,
                log_y=True,
                color_discrete_sequence=self.color_palette
            )
            
            # Add theoretical mass-radius relationships
            radius_range = np.logspace(-1, 2, 100)
            
            # Rocky planet relationship (approx)
            mass_rocky = radius_range ** 3.7
            fig.add_trace(go.Scatter(
                x=radius_range, y=mass_rocky,
                mode='lines',
                name='Rocky Planet Trend',
                line=dict(dash='dash', color='gray')
            ))
            
            fig.update_layout(height=500)
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating mass-radius plot: {str(e)}")
    
    def create_model_performance_chart(self, metrics_df: pd.DataFrame) -> go.Figure:
        """
        Create model performance comparison chart
        """
        try:
            if metrics_df.empty:
                return self._create_error_plot("No performance metrics available")
            
            # Melt the dataframe for plotting
            metrics_melted = metrics_df.melt(
                id_vars=['Model'], 
                value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                var_name='Metric', 
                value_name='Score'
            )
            
            fig = px.bar(
                metrics_melted,
                x='Model',
                y='Score',
                color='Metric',
                title="Model Performance Comparison",
                barmode='group',
                color_discrete_sequence=self.color_palette
            )
            
            fig.update_layout(
                yaxis_title="Score",
                height=500,
                yaxis=dict(range=[0, 1])
            )
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating performance chart: {str(e)}")
    
    def create_confusion_matrix(self, cm: np.ndarray, model_name: str, class_names: List[str] = None) -> go.Figure:
        """
        Create confusion matrix heatmap
        """
        try:
            if class_names is None:
                class_names = [f"Class {i}" for i in range(len(cm))]
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            fig = go.Figure(data=go.Heatmap(
                z=cm_normalized,
                x=class_names,
                y=class_names,
                colorscale='Blues',
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 12},
                hoverongaps=False
            ))
            
            fig.update_layout(
                title=f"Confusion Matrix - {model_name}",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=500,
                width=500
            )
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating confusion matrix: {str(e)}")
    
    def create_feature_importance_plot(self, importance_data: Dict[str, float], model_name: str) -> go.Figure:
        """
        Create feature importance plot
        """
        try:
            if not importance_data:
                return self._create_error_plot("No feature importance data available")
            
            # Sort features by importance
            sorted_features = sorted(importance_data.items(), key=lambda x: x[1], reverse=True)
            features, importance = zip(*sorted_features)
            
            fig = px.bar(
                x=list(importance),
                y=list(features),
                orientation='h',
                title=f"Feature Importance - {model_name}",
                labels={'x': 'Importance', 'y': 'Features'},
                color=list(importance),
                color_continuous_scale='Viridis'
            )
            
            fig.update_layout(height=max(400, len(features) * 30))
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating feature importance plot: {str(e)}")
    
    def create_orbital_characteristics_plot(self, df: pd.DataFrame) -> go.Figure:
        """
        Create 3D plot of orbital characteristics
        """
        try:
            required_cols = ['pl_orbper', 'pl_rade', 'pl_eqt']
            if not all(col in df.columns for col in required_cols):
                return self._create_error_plot("Missing required orbital characteristics columns")
            
            # Filter valid data
            valid_data = df[df[required_cols].notna().all(axis=1)]
            
            if len(valid_data) == 0:
                return self._create_error_plot("No valid orbital data available")
            
            color_col = 'exoplanet_type' if 'exoplanet_type' in valid_data.columns else None
            
            fig = px.scatter_3d(
                valid_data,
                x='pl_orbper',
                y='pl_rade',
                z='pl_eqt',
                color=color_col,
                title="Orbital Characteristics (Period, Radius, Temperature)",
                labels={
                    'pl_orbper': 'Orbital Period (days)',
                    'pl_rade': 'Planet Radius (Earth Radii)',
                    'pl_eqt': 'Equilibrium Temperature (K)'
                },
                log_x=True,
                color_discrete_sequence=self.color_palette
            )
            
            fig.update_layout(height=600)
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating orbital plot: {str(e)}")
    
    def create_discovery_timeline(self, df: pd.DataFrame) -> go.Figure:
        """
        Create discovery timeline chart
        """
        try:
            if 'disc_year' not in df.columns:
                return self._create_error_plot("No discovery year data available")
            
            # Count discoveries by year
            yearly_counts = df['disc_year'].value_counts().sort_index()
            
            if len(yearly_counts) == 0:
                return self._create_error_plot("No valid discovery year data")
            
            fig = px.bar(
                x=yearly_counts.index,
                y=yearly_counts.values,
                title="Exoplanet Discoveries by Year",
                labels={'x': 'Discovery Year', 'y': 'Number of Discoveries'}
            )
            
            fig.update_layout(height=400)
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating discovery timeline: {str(e)}")
    
    def create_stellar_properties_plot(self, df: pd.DataFrame) -> go.Figure:
        """
        Create stellar properties visualization
        """
        try:
            required_cols = ['st_teff', 'st_rad', 'st_mass']
            available_cols = [col for col in required_cols if col in df.columns]
            
            if len(available_cols) < 2:
                return self._create_error_plot("Not enough stellar property columns available")
            
            # Use first two available columns
            x_col, y_col = available_cols[:2]
            
            valid_data = df[[x_col, y_col]].dropna()
            
            if len(valid_data) == 0:
                return self._create_error_plot("No valid stellar data available")
            
            color_col = 'exoplanet_type' if 'exoplanet_type' in df.columns else None
            
            fig = px.scatter(
                valid_data,
                x=x_col,
                y=y_col,
                color=df[color_col] if color_col else None,
                title=f"Stellar Properties: {x_col} vs {y_col}",
                labels={
                    'st_teff': 'Stellar Temperature (K)',
                    'st_rad': 'Stellar Radius (Solar Radii)',
                    'st_mass': 'Stellar Mass (Solar Masses)'
                },
                color_discrete_sequence=self.color_palette
            )
            
            fig.update_layout(height=500)
            
            return fig
            
        except Exception as e:
            return self._create_error_plot(f"Error creating stellar properties plot: {str(e)}")
    
    def _create_error_plot(self, error_message: str) -> go.Figure:
        """
        Create a plot showing an error message
        """
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error: {error_message}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16, color="red")
        )
        fig.update_layout(
            title="Visualization Error",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            height=400
        )
        return fig
    
    def create_summary_dashboard(self, df: pd.DataFrame) -> Dict[str, go.Figure]:
        """
        Create a collection of summary visualizations
        """
        dashboard = {}
        
        try:
            # Planet type distribution
            dashboard['type_distribution'] = self.create_planet_type_distribution(df)
            
            # Feature distributions
            numerical_cols = ['pl_rade', 'pl_masse', 'pl_orbper', 'pl_eqt']
            for col in numerical_cols:
                if col in df.columns:
                    title = {
                        'pl_rade': 'Planet Radius Distribution',
                        'pl_masse': 'Planet Mass Distribution', 
                        'pl_orbper': 'Orbital Period Distribution',
                        'pl_eqt': 'Equilibrium Temperature Distribution'
                    }.get(col, f'{col} Distribution')
                    
                    dashboard[f'{col}_distribution'] = self.create_feature_distribution(df, col, title)
            
            # Mass-radius relationship
            if 'pl_rade' in df.columns and 'pl_masse' in df.columns:
                dashboard['mass_radius'] = self.create_mass_radius_plot(df)
            
            # Correlation heatmap
            dashboard['correlation'] = self.create_correlation_heatmap(df)
            
            # Discovery timeline
            if 'disc_year' in df.columns:
                dashboard['timeline'] = self.create_discovery_timeline(df)
                
        except Exception as e:
            st.error(f"Error creating dashboard: {str(e)}")
        
        return dashboard
