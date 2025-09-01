"""
Gestionnaire des données - Chargement et préparation
"""

import pandas as pd
import numpy as np
from datetime import datetime
import streamlit as st

class DataHandler:
    def __init__(self):
        self.df = None
        # Colonnes acceptées (flexible)
        self.sales_columns = ['Ventes', 'Sales', 'ventes', 'sales', 'Chiffre_Affaires', 'Volume']
        self.date_columns = ['Date', 'date', 'Periode', 'Mois', 'Month']
        
    def load_data(self, data_source):
        """
        Charge et valide les données - VERSION CORRIGÉE
        Gère: fichiers uploadés Streamlit, chemins fichiers, DataFrames
        """
        try:
            # 1. CHARGEMENT selon le type de source
            if isinstance(data_source, pd.DataFrame):
                df = data_source.copy()
            elif isinstance(data_source, str):
                # Chemin de fichier
                df = self._load_file_by_path(data_source)
            else:
                # Fichier uploaded Streamlit
                df = self._load_uploaded_file(data_source)
            
            if df is None:
                return None
            
            # 2. DÉTECTION ET NORMALISATION DES COLONNES
            df = self._normalize_columns(df)
            if df is None:
                return None
                
            # 3. NETTOYAGE ET PRÉPARATION
            df = self._clean_data(df)
            df = self._prepare_features(df)
            
            self.df = df
            return df
            
        except Exception as e:
            print(f"ERREUR DataHandler: {str(e)}")
            try:
                st.error(f"Erreur chargement: {str(e)}")
            except:
                pass  # Mode console
            return None
    
    def _load_file_by_path(self, file_path):
        """Charge un fichier local"""
        try:
            if file_path.endswith('.csv'):
                # Test différents séparateurs et encodages
                for sep in [';', ',', '\t']:
                    for encoding in ['utf-8-sig', 'utf-8', 'latin1']:
                        try:
                            df = pd.read_csv(file_path, sep=sep, encoding=encoding)
                            if len(df) > 0 and len(df.columns) >= 2:
                                return df
                        except:
                            continue
            else:
                # Excel
                df = pd.read_excel(file_path)
                return df
                
            print(f"Impossible de lire le fichier {file_path}")
            return None
            
        except Exception as e:
            print(f"Erreur lecture fichier: {e}")
            return None
    
    def _load_uploaded_file(self, uploaded_file):
        """Charge un fichier uploaded Streamlit"""
        try:
            if uploaded_file.name.endswith('.csv'):
                # Test différents paramètres
                for sep in [';', ',', '\t']:
                    try:
                        df = pd.read_csv(uploaded_file, sep=sep, encoding='utf-8-sig')
                        if len(df) > 0 and len(df.columns) >= 2:
                            return df
                    except:
                        uploaded_file.seek(0)  # Reset position
                        continue
            else:
                df = pd.read_excel(uploaded_file)
                return df
                
            return None
            
        except Exception as e:
            print(f"Erreur lecture upload: {e}")
            return None
    
    def _normalize_columns(self, df):
        """Normalise les noms de colonnes pour compatibilité"""
        df_cols = df.columns.tolist()
        
        # 1. DÉTECTION COLONNE VENTES
        sales_col = None
        for col in df_cols:
            if col in self.sales_columns or any(sales_name.lower() in col.lower() 
                                               for sales_name in ['vente', 'sale', 'chiffre', 'volume']):
                sales_col = col
                break
        
        if not sales_col:
            print(f"Colonne ventes introuvable. Colonnes disponibles: {df_cols}")
            return None
        
        # 2. DÉTECTION COLONNE DATE
        date_col = None
        for col in df_cols:
            if col in self.date_columns or any(date_name.lower() in col.lower() 
                                              for date_name in ['date', 'periode', 'mois', 'month']):
                date_col = col
                break
        
        if not date_col:
            print(f"Colonne date introuvable. Colonnes disponibles: {df_cols}")
            return None
        
        # 3. NORMALISATION DES NOMS
        df = df.rename(columns={
            sales_col: 'Ventes',
            date_col: 'Date'
        })
        
        print(f"Colonnes detectees: {sales_col} et {date_col}")
        
        return df
    
    def _clean_data(self, df):
        """Nettoie les données (valeurs manquantes, formats, etc.)"""
        original_length = len(df)
        
        # Conversion de la date (formats multiples)
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce', infer_datetime_format=True)
        
        # Suppression des lignes avec dates invalides
        df = df.dropna(subset=['Date'])
        
        if len(df) == 0:
            print("ERREUR: Aucune date valide trouvee")
            return None
        
        # Tri par date
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Conversion ventes en numérique
        df['Ventes'] = pd.to_numeric(df['Ventes'], errors='coerce')
        
        # Suppression des ventes invalides
        df = df.dropna(subset=['Ventes'])
        
        # Gestion des valeurs manquantes pour les ventes
        if df['Ventes'].isnull().any():
            print("ATTENTION: Valeurs manquantes detectees - interpolation appliquee")
            df['Ventes'] = df['Ventes'].interpolate(method='linear')
        
        # Validation des valeurs négatives
        if (df['Ventes'] < 0).any():
            print("ATTENTION: Valeurs negatives detectees - correction appliquee")
            df['Ventes'] = df['Ventes'].abs()
        
        if len(df) != original_length:
            print(f"Donnees nettoyees: {original_length} -> {len(df)} lignes")
        
        return df
    
    def _prepare_features(self, df):
        """Prépare les features supplémentaires"""
        # Colonne Promotions par défaut si absente
        if 'Promotions' not in df.columns:
            df['Promotions'] = 0
        
        # Features temporelles
        df['Annee'] = df['Date'].dt.year
        df['Mois'] = df['Date'].dt.month
        df['Trimestre'] = df['Date'].dt.quarter
        
        # Saisonnalité
        df['Saison'] = df['Mois'].map({
            12: 'Hiver', 1: 'Hiver', 2: 'Hiver',
            3: 'Printemps', 4: 'Printemps', 5: 'Printemps',
            6: 'Ete', 7: 'Ete', 8: 'Ete',
            9: 'Automne', 10: 'Automne', 11: 'Automne'
        })
        
        # Tendance (numérique pour les modèles)
        df['Tendance'] = range(len(df))
        
        return df
    
    def split_data(self, df, validation_months=6):
        """Sépare les données en train/test"""
        if len(df) < validation_months + 12:
            st.error(f"❌ Pas assez de données ({len(df)} mois). Minimum: {validation_months + 12}")
            return None, None
        
        split_idx = len(df) - validation_months
        train_data = df[:split_idx].copy()
        test_data = df[split_idx:].copy()
        
        return train_data, test_data
    
    def get_data_info(self, df):
        """Retourne les informations sur les données"""
        info = {
            'nb_mois': len(df),
            'periode': f"{df['Date'].min().strftime('%Y-%m')} à {df['Date'].max().strftime('%Y-%m')}",
            'ventes_moyenne': df['Ventes'].mean(),
            'ventes_min': df['Ventes'].min(),
            'ventes_max': df['Ventes'].max(),
            'promotions_count': df['Promotions'].sum()
        }
        return info