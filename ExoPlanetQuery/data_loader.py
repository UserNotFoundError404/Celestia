import pandas as pd
import numpy as np
import requests
from typing import Optional, List, Dict, Any
import streamlit as st
from urllib.parse import quote

class DataLoader:
    """
    DataLoader class for fetching exoplanet data from NASA Exoplanet Archive
    """
    
    def __init__(self):
        self.base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
        self.session = requests.Session()
        
    def _execute_query(self, query: str, format_type: str = "csv", timeout: int = 60) -> Optional[pd.DataFrame]:
        """
        Execute a TAP query and return results as DataFrame
        """
        try:
            params = {
                'query': query,
                'format': format_type
            }
            
            response = self.session.get(self.base_url, params=params, timeout=timeout)
            response.raise_for_status()
            
            if response.text.strip():
                # Read CSV data
                from io import StringIO
                df = pd.read_csv(StringIO(response.text))
                return df
            else:
                st.warning("Empty response from NASA Exoplanet Archive")
                return None
                
        except requests.exceptions.RequestException as e:
            st.error(f"Network error: {str(e)}")
            return None
        except Exception as e:
            st.error(f"Error parsing data: {str(e)}")
            return None
    
    def load_kepler_confirmed_planets(self, limit: int = 2000) -> Optional[pd.DataFrame]:
        """
        Load confirmed Kepler planets from the planetary systems table
        """
        top_clause = f"TOP {limit}" if limit else ""
        query = f"""
        SELECT {top_clause}
            pl_name, hostname, 
            pl_rade, pl_masse, pl_orbper, pl_eqt,
            st_rad, st_mass, st_teff,
            pl_orbsmax, pl_orbeccen,
            sy_dist, sy_vmag,
            disc_year, disc_facility
        FROM ps 
        WHERE 
            upper(soltype) LIKE '%CONF%' 
            AND pl_discmethod = 'Transit'
            AND disc_facility LIKE '%Kepler%'
            AND pl_rade IS NOT NULL
            AND pl_masse IS NOT NULL
            AND pl_orbper IS NOT NULL
        ORDER BY disc_year DESC, pl_name
        """
            
        return self._execute_query(query)
    
    def load_kepler_koi_cumulative(self, limit: int = 2000) -> Optional[pd.DataFrame]:
        """
        Load Kepler Objects of Interest from cumulative table
        """
        top_clause = f"TOP {limit}" if limit else ""
        query = f"""
        SELECT {top_clause}
            kepoi_name, kepler_name,
            koi_period as pl_orbper,
            koi_prad as pl_rade,
            koi_teq as pl_eqt,
            koi_sma as pl_orbsmax,
            koi_eccen as pl_orbeccen,
            koi_srad as st_rad,
            koi_smass as st_mass,
            koi_steff as st_teff,
            koi_pdisposition,
            koi_score
        FROM cumulative
        WHERE 
            koi_prad IS NOT NULL
            AND koi_period IS NOT NULL
            AND koi_teq IS NOT NULL
            AND koi_pdisposition IN ('CONFIRMED', 'CANDIDATE')
        ORDER BY koi_score DESC, kepoi_name
        """
            
        return self._execute_query(query)
    
    def load_tess_toi(self, limit: int = 2000) -> Optional[pd.DataFrame]:
        """
        Load TESS Objects of Interest
        """
        top_clause = f"TOP {limit}" if limit else ""
        query = f"""
        SELECT {top_clause}
            toi,
            pl_rade, pl_masse, pl_orbper, pl_eqt,
            st_rad, st_mass, st_teff,
            pl_orbsmax, pl_orbeccen,
            tfopwg_disp
        FROM toi
        WHERE 
            pl_rade IS NOT NULL
            AND pl_orbper IS NOT NULL
            AND tfopwg_disp IS NOT NULL
        ORDER BY toi
        """
            
        return self._execute_query(query)
    
    def load_planetary_systems(self, limit: int = 2000) -> Optional[pd.DataFrame]:
        """
        Load data from planetary systems composite table
        """
        top_clause = f"TOP {limit}" if limit else ""
        query = f"""
        SELECT {top_clause}
            pl_name, hostname,
            pl_rade, pl_masse, pl_orbper, pl_eqt,
            st_rad, st_mass, st_teff,
            pl_orbsmax, pl_orbeccen,
            sy_dist, sy_vmag,
            disc_year, disc_facility, pl_discmethod
        FROM pscomppars
        WHERE 
            pl_rade IS NOT NULL
            AND pl_orbper IS NOT NULL
            AND pl_discmethod IS NOT NULL
        ORDER BY disc_year DESC, pl_name
        """
            
        return self._execute_query(query)
    
    def classify_exoplanet_type(self, row: pd.Series) -> str:
        """
        Classify exoplanet type based on physical parameters
        """
        try:
            radius = float(row.get('pl_rade', 0))
            mass = float(row.get('pl_masse', 0)) if pd.notna(row.get('pl_masse')) else None
            period = float(row.get('pl_orbper', 0))
            temp = float(row.get('pl_eqt', 0)) if pd.notna(row.get('pl_eqt')) else 0
            
            # Classification based on radius, mass, and temperature
            if radius < 1.25:
                return "Super-Earth" if mass is None or mass > 1.0 else "Earth-like"
            elif radius < 2.0:
                return "Super-Earth"
            elif radius < 4.0:
                if temp > 1000 and period < 10:
                    return "Hot Neptune"
                return "Neptune-like"
            elif radius < 8.0:
                if temp > 1000 and period < 10:
                    return "Hot Jupiter"
                return "Jupiter-like"
            else:
                return "Giant Planet"
                
        except (ValueError, TypeError):
            return "Unknown"
    
    def combine_datasets(self, datasets: List[pd.DataFrame]) -> pd.DataFrame:
        """
        Combine multiple datasets and create a unified format
        """
        if not datasets:
            return pd.DataFrame()
        
        combined_dfs = []
        
        for df in datasets:
            if df is not None and not df.empty:
                # Standardize column names
                df_copy = df.copy()
                
                # Ensure we have the required columns
                required_columns = ['pl_rade', 'pl_orbper']
                if all(col in df_copy.columns for col in required_columns):
                    combined_dfs.append(df_copy)
        
        if not combined_dfs:
            return pd.DataFrame()
        
        # Concatenate all datasets
        combined = pd.concat(combined_dfs, ignore_index=True, sort=False)
        
        # Clean and process the combined data
        combined = self._clean_data(combined)
        
        # Add exoplanet type classification
        combined['exoplanet_type'] = combined.apply(self.classify_exoplanet_type, axis=1)
        
        return combined
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess the data
        """
        # Remove rows with invalid values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Remove obvious outliers (basic filtering)
        if 'pl_rade' in df.columns:
            df = df[(df['pl_rade'] > 0) & (df['pl_rade'] < 50)]  # Reasonable radius range
        
        if 'pl_masse' in df.columns:
            df = df[(df['pl_masse'].isna()) | ((df['pl_masse'] > 0) & (df['pl_masse'] < 5000))]  # Reasonable mass range
        
        if 'pl_orbper' in df.columns:
            df = df[(df['pl_orbper'] > 0) & (df['pl_orbper'] < 50000)]  # Reasonable period range
        
        if 'pl_eqt' in df.columns:
            df = df[(df['pl_eqt'].isna()) | ((df['pl_eqt'] > 50) & (df['pl_eqt'] < 5000))]  # Reasonable temperature range
        
        # Fill some missing values with reasonable defaults
        if 'st_teff' in df.columns:
            df['st_teff'] = df['st_teff'].fillna(5778)  # Solar temperature
        
        if 'st_rad' in df.columns:
            df['st_rad'] = df['st_rad'].fillna(1.0)  # Solar radius
        
        if 'st_mass' in df.columns:
            df['st_mass'] = df['st_mass'].fillna(1.0)  # Solar mass
        
        return df
    
    def get_data_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get information about the loaded dataset
        """
        if df is None or df.empty:
            return {}
        
        info = {
            'total_records': len(df),
            'columns': list(df.columns),
            'data_sources': df['data_source'].value_counts().to_dict() if 'data_source' in df.columns else {},
            'exoplanet_types': df['exoplanet_type'].value_counts().to_dict() if 'exoplanet_type' in df.columns else {},
            'missing_values': df.isnull().sum().to_dict(),
            'numerical_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        
        return info
