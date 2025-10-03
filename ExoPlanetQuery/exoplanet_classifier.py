import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import streamlit as st
from ml_models import ExoplanetMLModels

class ExoplanetClassifier:
    """
    High-level classifier for exoplanet type prediction
    """
    
    def __init__(self, ml_models: ExoplanetMLModels):
        self.ml_models = ml_models
        self.exoplanet_types = [
            "Earth-like",
            "Super-Earth", 
            "Neptune-like",
            "Hot Neptune",
            "Jupiter-like",
            "Hot Jupiter",
            "Giant Planet"
        ]
        
    def predict_single(self, input_data: pd.DataFrame, model_preference: str = None) -> Dict[str, Any]:
        """
        Classify a single exoplanet
        """
        try:
            # Use the ML model to make prediction
            prediction_result = self.ml_models.predict_single(input_data, model_preference)
            
            # Add additional classification insights
            prediction_result.update(self._get_classification_insights(input_data.iloc[0]))
            
            return prediction_result
            
        except Exception as e:
            st.error(f"Error in classification: {str(e)}")
            return {
                'prediction': 'Unknown',
                'confidence': 0.0,
                'error': str(e)
            }
    
    def predict_batch(self, input_data: pd.DataFrame, model_preference: str = None) -> Dict[str, Any]:
        """
        Classify multiple exoplanets
        """
        try:
            # Use the ML model to make predictions
            prediction_results = self.ml_models.predict_batch(input_data, model_preference)
            
            # Add classification statistics
            predictions = prediction_results['predictions']
            confidences = prediction_results['confidence']
            
            # Calculate statistics
            prediction_stats = {
                'total_predictions': len(predictions),
                'unique_types': len(set(predictions)),
                'type_distribution': pd.Series(predictions).value_counts().to_dict(),
                'average_confidence': np.mean(confidences),
                'high_confidence_count': np.sum(confidences > 0.8),
                'low_confidence_count': np.sum(confidences < 0.5)
            }
            
            prediction_results['statistics'] = prediction_stats
            
            return prediction_results
            
        except Exception as e:
            st.error(f"Error in batch classification: {str(e)}")
            return {
                'predictions': ['Unknown'] * len(input_data),
                'confidence': [0.0] * len(input_data),
                'error': str(e)
            }
    
    def _get_classification_insights(self, planet_data: pd.Series) -> Dict[str, Any]:
        """
        Generate insights about the classification
        """
        insights = {
            'characteristics': [],
            'similar_known_planets': [],
            'habitability_notes': '',
            'discovery_potential': ''
        }
        
        try:
            # Extract planet parameters
            radius = planet_data.get('pl_rade', 0)
            mass = planet_data.get('pl_masse', 0) 
            period = planet_data.get('pl_orbper', 0)
            temp = planet_data.get('pl_eqt', 0)
            stellar_mass = planet_data.get('st_mass', 1.0)
            stellar_temp = planet_data.get('st_teff', 5778)
            
            # Generate characteristics based on physical parameters
            if radius > 0:
                if radius < 1.25:
                    insights['characteristics'].append("Small rocky planet, similar to Earth/Venus")
                elif radius < 2.0:
                    insights['characteristics'].append("Larger than Earth, likely rocky with thick atmosphere")
                elif radius < 4.0:
                    insights['characteristics'].append("Mini-Neptune, likely with substantial atmosphere")
                else:
                    insights['characteristics'].append("Large gas giant")
            
            if temp > 0:
                if temp > 2000:
                    insights['characteristics'].append("Extremely hot, molten surface likely")
                elif temp > 1000:
                    insights['characteristics'].append("Very hot, no liquid water possible")
                elif temp > 373:
                    insights['characteristics'].append("Hot, above water boiling point")
                elif temp > 273:
                    insights['characteristics'].append("Temperate, liquid water possible")
                else:
                    insights['characteristics'].append("Cold, likely frozen")
            
            if period > 0:
                if period < 1:
                    insights['characteristics'].append("Ultra-short period, tidally locked")
                elif period < 10:
                    insights['characteristics'].append("Short period, very close to star")
                elif period < 100:
                    insights['characteristics'].append("Moderate orbital period")
                else:
                    insights['characteristics'].append("Long orbital period, distant from star")
            
            # Habitability assessment
            if (0.8 <= radius <= 1.5 and 
                273 <= temp <= 373 and 
                period > 10):
                insights['habitability_notes'] = "Potentially habitable - in the right size and temperature range"
            elif radius <= 2.0 and 200 <= temp <= 400:
                insights['habitability_notes'] = "Possibly habitable - requires more detailed study"
            else:
                insights['habitability_notes'] = "Unlikely to be habitable based on current parameters"
            
            # Discovery potential assessment
            if radius > 2.0 or (radius > 1.0 and period < 50):
                insights['discovery_potential'] = "Good candidate for atmospheric characterization"
            elif radius > 0.5 and period < 20:
                insights['discovery_potential'] = "Suitable for follow-up observations"
            else:
                insights['discovery_potential'] = "Challenging target for detailed study"
                
        except Exception as e:
            insights['error'] = f"Error generating insights: {str(e)}"
        
        return insights
    
    def get_classification_confidence_interpretation(self, confidence: float) -> str:
        """
        Interpret confidence score
        """
        if confidence >= 0.9:
            return "Very High - The model is very confident in this classification"
        elif confidence >= 0.7:
            return "High - The model has good confidence in this classification"
        elif confidence >= 0.5:
            return "Moderate - The model has some confidence, but consider additional data"
        elif confidence >= 0.3:
            return "Low - The classification is uncertain, more data needed"
        else:
            return "Very Low - The model cannot reliably classify this exoplanet"
    
    def suggest_additional_observations(self, planet_data: pd.Series, prediction: str, confidence: float) -> List[str]:
        """
        Suggest additional observations that could improve classification
        """
        suggestions = []
        
        try:
            # Check for missing critical parameters
            if pd.isna(planet_data.get('pl_masse')):
                suggestions.append("Radial velocity measurements to determine planet mass")
            
            if pd.isna(planet_data.get('pl_eqt')):
                suggestions.append("Better stellar parameters to calculate equilibrium temperature")
            
            if pd.isna(planet_data.get('pl_orbeccen')):
                suggestions.append("Long-term monitoring to determine orbital eccentricity")
            
            # Low confidence suggestions
            if confidence < 0.7:
                suggestions.append("Transit spectroscopy to study atmospheric composition")
                suggestions.append("More precise radius measurements")
                suggestions.append("Better characterization of host star properties")
            
            # Type-specific suggestions
            if prediction in ["Super-Earth", "Earth-like"]:
                suggestions.append("Search for atmospheric biosignatures")
                suggestions.append("Thermal phase curve observations")
            
            elif prediction in ["Hot Jupiter", "Jupiter-like"]:
                suggestions.append("Atmospheric transmission spectroscopy")
                suggestions.append("Search for moons or rings")
            
            elif prediction in ["Neptune-like", "Hot Neptune"]:
                suggestions.append("Study atmospheric escape processes")
                suggestions.append("Search for hydrogen/helium atmosphere")
                
        except Exception as e:
            suggestions.append(f"Error generating suggestions: {str(e)}")
        
        return suggestions if suggestions else ["No specific suggestions - classification appears reliable"]
    
    def compare_to_known_planets(self, planet_data: pd.Series) -> List[Dict[str, Any]]:
        """
        Compare input planet to well-known exoplanets
        """
        known_planets = [
            {
                'name': 'Earth',
                'radius': 1.0,
                'mass': 1.0,
                'period': 365.25,
                'temp': 287,
                'type': 'Earth-like'
            },
            {
                'name': 'HD 209458 b (Osiris)',
                'radius': 1.38,
                'mass': 0.69,
                'period': 3.52,
                'temp': 1130,
                'type': 'Hot Jupiter'
            },
            {
                'name': 'Kepler-22b',
                'radius': 2.4,
                'mass': np.nan,
                'period': 290,
                'temp': 262,
                'type': 'Super-Earth'
            },
            {
                'name': 'HAT-P-11b',
                'radius': 4.7,
                'mass': 25.8,
                'period': 4.89,
                'temp': 878,
                'type': 'Hot Neptune'
            }
        ]
        
        try:
            input_radius = planet_data.get('pl_rade', 0)
            input_temp = planet_data.get('pl_eqt', 0)
            input_period = planet_data.get('pl_orbper', 0)
            
            similarities = []
            
            for known_planet in known_planets:
                similarity_score = 0
                comparison_notes = []
                
                # Compare radius
                if input_radius > 0 and known_planet['radius'] > 0:
                    radius_ratio = min(input_radius, known_planet['radius']) / max(input_radius, known_planet['radius'])
                    similarity_score += radius_ratio * 0.4
                    comparison_notes.append(f"Radius: {input_radius:.2f} vs {known_planet['radius']:.2f} R⊕")
                
                # Compare temperature
                if input_temp > 0 and known_planet['temp'] > 0:
                    temp_diff = abs(input_temp - known_planet['temp'])
                    temp_similarity = max(0, 1 - temp_diff / 1000)  # Normalize by 1000K
                    similarity_score += temp_similarity * 0.3
                    comparison_notes.append(f"Temperature: {input_temp:.0f} vs {known_planet['temp']:.0f} K")
                
                # Compare period
                if input_period > 0 and known_planet['period'] > 0:
                    period_ratio = min(input_period, known_planet['period']) / max(input_period, known_planet['period'])
                    similarity_score += period_ratio * 0.3
                    comparison_notes.append(f"Period: {input_period:.2f} vs {known_planet['period']:.2f} days")
                
                if similarity_score > 0.5:  # Only include reasonably similar planets
                    similarities.append({
                        'planet': known_planet['name'],
                        'similarity_score': similarity_score,
                        'type': known_planet['type'],
                        'notes': comparison_notes
                    })
            
            # Sort by similarity score
            similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            return similarities[:3]  # Return top 3 most similar
            
        except Exception as e:
            return [{'error': f"Error comparing to known planets: {str(e)}"}]
    
    def get_exoplanet_type_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions of exoplanet types
        """
        return {
            "Earth-like": "Rocky planets similar in size to Earth (R < 1.25 R⊕), potentially habitable",
            "Super-Earth": "Rocky planets larger than Earth but smaller than Neptune (1.25-2 R⊕)",
            "Neptune-like": "Gas planets similar to Neptune with thick atmospheres (2-4 R⊕)",
            "Hot Neptune": "Neptune-sized planets orbiting very close to their stars, extremely hot",
            "Jupiter-like": "Large gas giants similar to Jupiter (4-8 R⊕), far from their stars",
            "Hot Jupiter": "Jupiter-sized planets orbiting very close to their stars, tidally locked",
            "Giant Planet": "Very large planets, bigger than Jupiter (>8 R⊕)"
        }
