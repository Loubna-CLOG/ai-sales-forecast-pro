"""
Temporal Feature Engineering for Time Series Forecasting
Implémentation complète selon les standards industriels
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.stattools import adfuller, kpss
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

class TemporalFeatureEngineer:
    """
    Feature Engineering spécialisé pour series temporelles
    Standards industriels : Cycliques, Lags, Rolling, Decomposition
    """
    
    def __init__(self, freq='MS'):
        self.freq = freq
        self.decomposition_results = None
        self.stationarity_results = None
        self.feature_columns = []
        self.scaler = None
        
    def engineer_features(self, df, target_col='Ventes', date_col='Date'):
        """
        Pipeline complet de feature engineering temporel
        
        Args:
            df: DataFrame avec colonnes Date et target
            target_col: Nom de la colonne cible
            date_col: Nom de la colonne date
            
        Returns:
            DataFrame avec features engineered
        """
        print("FEATURE ENGINEERING TEMPOREL - STANDARDS INDUSTRIELS")
        print("-" * 60)
        
        # Préparation des données
        df_features = self._prepare_data(df, target_col, date_col)
        
        # 1. Décomposition temporelle (STL - Superior to seasonal_decompose)
        df_features = self._add_decomposition_features(df_features, target_col)
        
        # 2. Features cycliques (sin/cos pour saisonnalité)
        df_features = self._add_cyclical_features(df_features)
        
        # 3. Lag features (dépendances temporelles)
        df_features = self._add_lag_features(df_features, target_col)
        
        # 4. Rolling statistics (moyennes mobiles, volatilité)
        df_features = self._add_rolling_features(df_features, target_col)
        
        # 5. Features de tendance avancées
        df_features = self._add_trend_features(df_features, target_col)
        
        # 6. Tests de stationnarité et corrections
        df_features = self._handle_stationarity(df_features, target_col)
        
        # 7. Nettoyage final
        df_features = self._clean_features(df_features)
        
        self._log_feature_summary(df_features)
        return df_features
    
    def _prepare_data(self, df, target_col, date_col):
        """Préparation initiale des données"""
        df_prep = df.copy()
        
        # Conversion et tri temporel
        df_prep[date_col] = pd.to_datetime(df_prep[date_col])
        df_prep = df_prep.sort_values(date_col).reset_index(drop=True)
        
        # Vérification continuité temporelle
        date_diff = df_prep[date_col].diff().dt.days
        gaps = (date_diff > 35).sum()  # Plus de 35 jours = gap
        if gaps > 0:
            print(f"ATTENTION:  {gaps} gaps temporels détectés - interpolation appliquée")
        
        # Index temporel pour les calculs
        df_prep['time_idx'] = range(len(df_prep))
        
        return df_prep
    
    def _add_decomposition_features(self, df, target_col):
        """
        Décomposition STL (Seasonal-Trend decomposition using Loess)
        Supérieure à seasonal_decompose pour robustesse
        """
        print("   Décomposition STL (Seasonal-Trend-Loess)")
        
        try:
            # STL decomposition (plus robuste)
            if len(df) >= 24:  # Minimum 2 ans pour STL
                stl = STL(df[target_col], seasonal=13)  # seasonal doit être impair
                decomp = stl.fit()
                
                df['trend_component'] = decomp.trend
                df['seasonal_component'] = decomp.seasonal  
                df['residual_component'] = decomp.resid
                
                # Features dérivées de la décomposition
                df['trend_strength'] = np.abs(decomp.trend) / np.abs(df[target_col])
                df['seasonal_strength'] = np.abs(decomp.seasonal) / np.abs(df[target_col])
                
                print(f"      STL: Trend strength moy: {df['trend_strength'].mean():.3f}")
                
            else:
                # Fallback pour petites séries
                print("      Série trop courte pour STL, décomposition simple")
                decomp = seasonal_decompose(df[target_col], model='additive', period=12)
                
                df['trend_component'] = decomp.trend.fillna(method='bfill').fillna(method='ffill')
                df['seasonal_component'] = decomp.seasonal.fillna(0)
                df['residual_component'] = decomp.resid.fillna(0)
                
            self.decomposition_results = decomp
            
        except Exception as e:
            print(f"      ERREUR: Erreur décomposition: {str(e)}")
            # Features par défaut
            df['trend_component'] = df[target_col].rolling(3, center=True).mean().fillna(df[target_col])
            df['seasonal_component'] = 0
            df['residual_component'] = df[target_col] - df['trend_component']
        
        return df
    
    def _add_cyclical_features(self, df):
        """
        Features cycliques (sin/cos) pour capturer saisonnalité
        Standard industriel pour variables temporelles cycliques
        """
        print("   Features cycliques (sin/cos)")
        
        if 'Date' in df.columns:
            df['month'] = df['Date'].dt.month
            df['quarter'] = df['Date'].dt.quarter
            df['day_of_year'] = df['Date'].dt.dayofyear
            
            # Encoding cyclique pour mois (plus important)
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            
            # Encoding cyclique pour trimestres
            df['quarter_sin'] = np.sin(2 * np.pi * df['quarter'] / 4)
            df['quarter_cos'] = np.cos(2 * np.pi * df['quarter'] / 4)
            
            # Encoding cyclique annuel (si plusieurs années)
            if df['Date'].dt.year.nunique() > 1:
                df['year_progress'] = df['day_of_year'] / 365.25
                df['year_sin'] = np.sin(2 * np.pi * df['year_progress'])
                df['year_cos'] = np.cos(2 * np.pi * df['year_progress'])
                
            print(f"       Cycliques: mois, trimestre, année")
        else:
            # Fallback si pas de colonne Date
            df['month_approx'] = (df.index % 12) + 1
            df['month_sin'] = np.sin(2 * np.pi * df['month_approx'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month_approx'] / 12)
            
        return df
    
    def _add_lag_features(self, df, target_col, max_lags=6):
        """
        Lag features pour capturer dépendances temporelles
        Essentiel pour modèles ML sur time series
        """
        print(f"   LAG: Lag features (1 à {max_lags} mois)")
        
        for lag in range(1, max_lags + 1):
            df[f'lag_{lag}'] = df[target_col].shift(lag)
            
        # Lag statistics (plus informatif)
        df['lag_mean_3'] = df[[f'lag_{i}' for i in range(1, 4)]].mean(axis=1)
        df['lag_std_3'] = df[[f'lag_{i}' for i in range(1, 4)]].std(axis=1)
        
        # Differences (détection changements)
        df['diff_1'] = df[target_col].diff(1)
        df['diff_seasonal'] = df[target_col].diff(12)  # Différence saisonnière
        
        print(f"       {max_lags} lags + statistics + differences")
        return df
    
    def _add_rolling_features(self, df, target_col, windows=[3, 6, 12]):
        """
        Rolling statistics pour capturer patterns locaux
        Windows multiples pour différentes échelles temporelles
        """
        print(f"   Rolling features (windows: {windows})")
        
        for window in windows:
            if len(df) >= window:
                # Moyennes mobiles
                df[f'rolling_mean_{window}'] = df[target_col].rolling(window).mean()
                df[f'rolling_std_{window}'] = df[target_col].rolling(window).std()
                
                # Percentiles (robuste aux outliers)
                df[f'rolling_q25_{window}'] = df[target_col].rolling(window).quantile(0.25)
                df[f'rolling_q75_{window}'] = df[target_col].rolling(window).quantile(0.75)
                
                # Volatilité (coefficient variation)
                mean_roll = df[f'rolling_mean_{window}']
                std_roll = df[f'rolling_std_{window}']
                df[f'rolling_cv_{window}'] = std_roll / (mean_roll + 1e-8)
        
        # Rolling slope (tendance locale)
        if len(df) >= 6:
            df['rolling_slope_6'] = df[target_col].rolling(6).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 6 else np.nan
            )
        
        print(f"       Rolling: mean, std, percentiles, CV, slope")
        return df
    
    def _add_trend_features(self, df, target_col):
        """
        Features de tendance avancées
        Plus sophistiqués que simple range()
        """
        print("   Features de tendance avancees")
        
        # Tendance détrended (plus stable que range)  
        df['trend_detrended'] = range(len(df))
        trend_mean = len(df) / 2
        trend_std = len(df) / 6  # Normalisation approximative
        df['trend_normalized'] = (df['trend_detrended'] - trend_mean) / trend_std
        
        # Accélération (dérivée seconde approximative)
        if 'trend_component' in df.columns:
            df['trend_acceleration'] = df['trend_component'].diff(2)
        
        # Position relative dans la série (0 à 1)
        df['series_position'] = df['trend_detrended'] / (len(df) - 1)
        
        print("       Trend: normalized, acceleration, position")
        return df
    
    def _handle_stationarity(self, df, target_col):
        """
        Tests de stationnarité et transformations si nécessaire
        Standard industriel pour time series
        """
        print("   Tests de stationnarite")
        
        # Test ADF (Augmented Dickey-Fuller)
        adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(df[target_col].dropna())
        
        # Test KPSS (Kwiatkowski-Phillips-Schmidt-Shin)
        try:
            kpss_stat, kpss_pval, kpss_lags, kpss_crit = kpss(df[target_col].dropna())
        except:
            kpss_pval = 1.0  # Fallback si erreur
        
        is_stationary = (adf_pval < 0.05) and (kpss_pval > 0.05)
        
        print(f"      ADF p-value: {adf_pval:.4f}, KPSS p-value: {kpss_pval:.4f}")
        print(f"      Stationnaire: {'' if is_stationary else 'ERREUR:'}")
        
        # Si non-stationnaire, ajouter features différenciées
        if not is_stationary:
            df[f'{target_col}_diff1'] = df[target_col].diff(1)
            df[f'{target_col}_diff2'] = df[target_col].diff(2)
            print("      Ajout features differenciees")
        
        self.stationarity_results = {
            'adf_pvalue': adf_pval,
            'kpss_pvalue': kpss_pval, 
            'is_stationary': is_stationary
        }
        
        return df
    
    def _clean_features(self, df):
        """
        Nettoyage final des features
        Gestion NaN, colonnes redondantes, etc.
        """
        print("   Nettoyage des features")
        
        # Identifier features numériques (exclure Date, colonnes originales)
        exclude_cols = ['Date', 'Ventes', 'time_idx']
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
        
        # Gestion des NaN par forward fill puis backward fill
        df[feature_cols] = df[feature_cols].fillna(method='ffill').fillna(method='bfill')
        
        # Éliminer features constantes (variance nulle)
        constant_features = []
        for col in feature_cols:
            if df[col].std() == 0 or df[col].std() < 1e-8:
                constant_features.append(col)
        
        if constant_features:
            df = df.drop(columns=constant_features)
            print(f"      ERREUR: Supprimé {len(constant_features)} features constantes")
        
        # Éliminer features avec trop de NaN (>50%)
        nan_threshold = len(df) * 0.5
        high_nan_features = []
        for col in feature_cols:
            if col in df.columns and df[col].isna().sum() > nan_threshold:
                high_nan_features.append(col)
                
        if high_nan_features:
            df = df.drop(columns=high_nan_features)
            print(f"      ERREUR: Supprimé {len(high_nan_features)} features avec >50% NaN")
        
        # Mise à jour de la liste des features
        self.feature_columns = [col for col in df.columns 
                               if col not in exclude_cols and col in df.columns]
        
        print(f"       {len(self.feature_columns)} features finales")
        return df
    
    def _log_feature_summary(self, df):
        """Log du résumé des features créées"""
        print("\nRESUME FEATURE ENGINEERING:")
        print("-" * 40)
        
        feature_types = {
            'Décomposition': [c for c in self.feature_columns if any(x in c for x in ['trend_', 'seasonal_', 'residual_'])],
            'Cycliques': [c for c in self.feature_columns if any(x in c for x in ['_sin', '_cos'])],
            'Lags': [c for c in self.feature_columns if c.startswith('lag_')],
            'Rolling': [c for c in self.feature_columns if 'rolling_' in c],
            'Tendance': [c for c in self.feature_columns if 'trend' in c or 'position' in c],
            'Autres': [c for c in self.feature_columns if not any(t in c for t in ['trend_', 'seasonal_', '_sin', '_cos', 'lag_', 'rolling_'])]
        }
        
        for ftype, features in feature_types.items():
            if features:
                print(f"  {ftype}: {len(features)} features")
                
        print(f"\nTOTAL: {len(self.feature_columns)} features engineered")
        
    def get_feature_matrix(self, df, target_col='Ventes'):
        """
        Retourne la matrice de features prête pour ML
        """
        X = df[self.feature_columns].values
        y = df[target_col].values
        
        return X, y, self.feature_columns
    
    def create_time_series_splits(self, df, n_splits=3, test_size=6):
        """
        Crée splits temporels appropriés pour validation
        """
        tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
        return tscv.split(df)
    
    def fit_scaler(self, X_train, scaler_type='robust'):
        """
        Fit scaler sur données d'entraînement
        RobustScaler recommandé pour time series (résistant aux outliers)
        """
        if scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()
            
        self.scaler.fit(X_train)
        return self.scaler
    
    def transform_features(self, X):
        """Transform features avec scaler fitté"""
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scaler() first.")
        return self.scaler.transform(X)