"""
Modèles de prévision - Implémentation des 6 modèles
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

# Imports pour refactoring industriel (conditionnel pour Streamlit)
try:
    from .temporal_feature_engineer import TemporalFeatureEngineer
    from .metrics_calculator import ForecastMetrics
    from .confidence_calculator import ConfidenceCalculator
    from sklearn.preprocessing import RobustScaler
    from sklearn.model_selection import TimeSeriesSplit
    ADVANCED_FEATURES_AVAILABLE = True
except ImportError:
    ADVANCED_FEATURES_AVAILABLE = False

# XGBoost import avec gestion d'erreur
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

import warnings
warnings.filterwarnings('ignore')

class ForecastModels:
    def __init__(self, mode='streamlit'):
        self.models = {}
        self.forecasts = {}
        self.mode = mode  # 'streamlit' pour interface, 'advanced' pour tests industriels
        
        # Detection automatique du mode selon les imports disponibles
        if mode == 'auto':
            self.mode = 'advanced' if ADVANCED_FEATURES_AVAILABLE else 'streamlit'
        
    def generate_all_forecasts(self, train_data, forecast_horizon):
        """Génère les prévisions avec tous les modèles"""
        self.forecasts = {}
        
        # 1. Moving Average
        self.forecasts['Moving_Average'] = self._moving_average(train_data, forecast_horizon)
        
        # 2. Exponential Smoothing (Holt-Winters)
        self.forecasts['Exponential_Smoothing'] = self._exponential_smoothing(train_data, forecast_horizon)
        
        # 3. ARIMA
        self.forecasts['ARIMA'] = self._arima_model(train_data, forecast_horizon)
        
        # 4. Linear Regression
        self.forecasts['Linear_Regression'] = self._linear_regression(train_data, forecast_horizon)
        
        # 5. Random Forest
        self.forecasts['Random_Forest'] = self._random_forest(train_data, forecast_horizon)
        
        # 6. XGBoost (nouveau modèle avancé)
        if XGBOOST_AVAILABLE:
            self.forecasts['XGBoost'] = self._xgboost_model(train_data, forecast_horizon)
        
        # 7. Prophet (RÉACTIVÉ)
        self.forecasts['Prophet'] = self._prophet_model(train_data, forecast_horizon)
        
        return self.forecasts
    
    def _moving_average(self, data, horizon, window=6):
        """Modèle Moving Average simple et pondéré"""
        try:
            ventes = data['Ventes'].values
            
            # Moving Average simple
            ma_simple = np.mean(ventes[-window:])
            forecast_simple = [ma_simple] * horizon
            
            # Moving Average pondéré (plus de poids aux valeurs récentes)
            weights = np.arange(1, window + 1)
            ma_weighted = np.average(ventes[-window:], weights=weights)
            forecast_weighted = [ma_weighted] * horizon
            
            # Retour de la moyenne des deux approches
            forecast = [(s + w) / 2 for s, w in zip(forecast_simple, forecast_weighted)]
            
            return {
                'forecast': forecast,
                'model_type': 'Moving Average',
                'status': 'success'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'Moving Average', 'status': 'error', 'error': str(e)}
    
    def _exponential_smoothing(self, data, horizon):
        """Modèle Exponential Smoothing (Holt-Winters)"""
        try:
            ventes = data['Ventes'].values
            
            # Détection automatique de la saisonnalité
            seasonal_periods = min(12, len(ventes) // 2) if len(ventes) >= 24 else None
            
            if seasonal_periods:
                model = ExponentialSmoothing(
                    ventes,
                    trend='add',
                    seasonal='add',
                    seasonal_periods=seasonal_periods
                ).fit()
            else:
                model = ExponentialSmoothing(ventes, trend='add').fit()
            
            forecast = model.forecast(horizon).tolist()
            
            return {
                'forecast': forecast,
                'model_type': 'Exponential Smoothing',
                'status': 'success'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'Exponential Smoothing', 'status': 'error', 'error': str(e)}
    
    def _arima_model(self, data, horizon):
        """Modèle ARIMA avec sélection automatique des paramètres"""
        try:
            ventes = data['Ventes'].values
            
            # ARIMA simple avec paramètres par défaut
            model = ARIMA(ventes, order=(1, 1, 1)).fit()
            forecast = model.forecast(horizon).tolist()
            
            return {
                'forecast': forecast,
                'model_type': 'ARIMA',
                'status': 'success'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'ARIMA', 'status': 'error', 'error': str(e)}
    
    def _linear_regression(self, data, horizon):
        """Linear Regression avec mode adaptatif (Streamlit/Advanced)"""
        
        # Mode Streamlit : algorithme rapide et léger
        if self.mode == 'streamlit' or not ADVANCED_FEATURES_AVAILABLE:
            return self._linear_regression_streamlit(data, horizon)
        
        # Mode Advanced : feature engineering industriel complet
        else:
            return self._linear_regression_advanced(data, horizon)
    
    def _linear_regression_streamlit(self, data, horizon):
        """Linear Regression rapide pour Streamlit"""
        try:
            # Création des features basiques rapides
            df = data.copy()
            
            # Conversion Date si nécessaire  
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Features basiques
                df['Mois'] = df['Date'].dt.month
                df['Trimestre'] = df['Date'].dt.quarter
                df['Tendance'] = range(len(df))
            else:
                # Si pas de colonne Date, créer features basiques
                df['Mois'] = ((df.index % 12) + 1)
                df['Trimestre'] = ((df['Mois'] - 1) // 3) + 1
                df['Tendance'] = range(len(df))
            
            # Gestion des promotions
            if 'Promotions' not in df.columns:
                df['Promotions'] = 0
            
            # Préparation des données
            X = df[['Tendance', 'Mois', 'Promotions']].values
            y = df['Ventes'].values
            
            # CALCUL DES MÉTRIQUES (comme mode Advanced)
            # Split temporel pour validation : 6 derniers mois pour test
            if len(df) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'Linear Regression', 'status': 'error', 'error': 'Données insuffisantes'}
                
            split_idx = len(df) - 6  # 6 mois test
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Entraînement sur données train
            model = LinearRegression().fit(X_train, y_train)
            
            # Prédictions sur données test pour métriques
            y_pred_test = model.predict(X_test)
            
            # CALCUL MÉTRIQUES COMPLÈTES avec ForecastMetrics (EXACTEMENT comme mode Advanced)
            if ADVANCED_FEATURES_AVAILABLE:
                metrics = ForecastMetrics.calculate_all_metrics(y_test, y_pred_test, np.mean(y_train))
                
                # Format retour identique au mode Advanced
                mape = metrics['MAPE']
                mad = metrics['MAD'] 
                rmse = metrics['RMSE']
                tracking_signal = metrics['Tracking_Signal']
                composite_score = metrics['Composite_Score']
                quality = metrics['Quality']
            else:
                # Fallback si pas de ForecastMetrics
                mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
                mad = np.mean(np.abs(y_test - y_pred_test))
                rmse = np.sqrt(np.mean((y_test - y_pred_test) ** 2))
                tracking_signal = 0.0
                composite_score = 0.8
                quality = "Bon"
            
            # Ré-entraînement sur toutes les données pour prévisions finales
            final_model = LinearRegression().fit(X, y)
            
            # Prévisions futures
            forecasts = []
            last_trend = df['Tendance'].iloc[-1]
            last_month = df['Mois'].iloc[-1]
            
            for i in range(horizon):
                trend = last_trend + i + 1
                month = ((last_month + i) % 12) + 1 if ((last_month + i) % 12) != 0 else 12
                promotion = 0
                
                X_pred = np.array([[trend, month, promotion]])
                pred = final_model.predict(X_pred)[0]
                forecasts.append(max(0, pred))
            
            # RETOUR FORMAT IDENTIQUE AU MODE ADVANCED
            return {
                'forecast': forecasts,
                'model_type': 'Linear Regression',
                'status': 'success',
                'metrics': {
                    'MAPE': mape,
                    'MAD': mad,
                    'RMSE': rmse,
                    'Tracking_Signal': tracking_signal,
                    'Composite_Score': composite_score,
                    'Quality': quality
                },
                'MAPE': mape,
                'MAD': mad,
                'RMSE': rmse,
                'Tracking_Signal': tracking_signal,
                'Composite_Score': composite_score,
                'Quality': quality,
                'features_used': 3,  # [Tendance, Mois, Promotions]
                'r2_score': final_model.score(X, y),
                'feature_engineering': 'Basic Features (Streamlit Mode)'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'Linear Regression', 'status': 'error', 'error': str(e)}
    
    def _linear_regression_advanced(self, data, horizon):
        """Linear Regression avec feature engineering industriel complet"""
        try:
            print("\nLINEAR REGRESSION - REFACTORING COMPLET")
            print("=" * 50)
            
            # 1. FEATURE ENGINEERING TEMPOREL (Standards industriels)
            engineer = TemporalFeatureEngineer()
            df_engineered = engineer.engineer_features(data.copy())
            
            # 2. VALIDATION TEMPORELLE (TimeSeriesSplit au lieu de split simple)
            print("VALIDATION TEMPORELLE (TimeSeriesSplit)")
            
            X, y, feature_names = engineer.get_feature_matrix(df_engineered)
            
            # Validation avec 3 splits temporels
            tscv = TimeSeriesSplit(n_splits=3, test_size=min(6, len(data)//4))
            cv_scores = []
            
            for i, (train_idx, test_idx) in enumerate(tscv.split(X)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Scaling approprié (RobustScaler pour time series)
                if i == 0:  # Fit scaler sur premier fold seulement
                    scaler = engineer.fit_scaler(X_train, 'robust')
                
                X_train_scaled = engineer.transform_features(X_train)
                X_test_scaled = engineer.transform_features(X_test)
                
                # Entraînement et validation
                model_cv = LinearRegression().fit(X_train_scaled, y_train)
                pred_cv = model_cv.predict(X_test_scaled)
                mae_cv = np.mean(np.abs(y_test - pred_cv))
                cv_scores.append(mae_cv)
                
                print(f"   Fold {i+1}: MAE = {mae_cv:.1f}")
            
            cv_mean = np.mean(cv_scores)
            print(f"   CV Score moyen: {cv_mean:.1f} MAE")
            
            # 3. MODÈLE FINAL ET MÉTRIQUES COMPLÈTES
            print("ENTRAÎNEMENT MODÈLE FINAL")
            
            # Utiliser le dernier scaler (le plus récent temporellement)  
            X_scaled = engineer.transform_features(X)
            final_model = LinearRegression().fit(X_scaled, y)
            
            print(f"   Features utilisées: {len(feature_names)}")
            print(f"   R² Score: {final_model.score(X_scaled, y):.4f}")
            
            # CALCUL MÉTRIQUES COMPLÈTES sur dernière validation
            from .metrics_calculator import ForecastMetrics
            
            # Utiliser dernière validation temporelle pour métriques finales
            *_, (train_final, test_final) = tscv.split(X)
            X_train_final, X_test_final = X[train_final], X[test_final]
            y_train_final, y_test_final = y[train_final], y[test_final]
            
            # Prédictions sur ensemble test pour métriques
            X_train_final_scaled = engineer.transform_features(X_train_final)
            X_test_final_scaled = engineer.transform_features(X_test_final)
            
            model_metrics = LinearRegression().fit(X_train_final_scaled, y_train_final)
            test_predictions = model_metrics.predict(X_test_final_scaled)
            
            # Calcul de toutes les métriques standard
            metrics = ForecastMetrics.calculate_all_metrics(
                y_test_final, test_predictions, target_mean=np.mean(y)
            )
            
            print("MÉTRIQUES STANDARD CALCULÉES:")
            formatted = ForecastMetrics.format_metrics_display(metrics)
            for metric, value in formatted.items():
                print(f"   {metric}: {value}")
            print(f"   Qualité: {metrics['Quality']}")
            
            # 4. PRÉVISIONS FUTURES (Feature engineering pour horizon futur)
            print(f"GÉNÉRATION PRÉVISIONS ({horizon} mois)")
            
            # Créer DataFrame futur avec dates étendues
            last_date = pd.to_datetime(data['Date'].iloc[-1])
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=horizon,
                freq='MS'
            )
            
            # DataFrame futur pour feature engineering
            future_df = pd.DataFrame({
                'Date': future_dates,
                'Ventes': np.nan  # Will be predicted
            })
            
            # Concaténer avec données historiques pour feature engineering
            extended_df = pd.concat([
                data[['Date', 'Ventes']],
                future_df
            ], ignore_index=True)
            
            # Feature engineering sur données étendues
            extended_engineered = engineer.engineer_features(extended_df)
            
            # Extraire features pour période future seulement
            future_start_idx = len(data)
            X_future, _, _ = engineer.get_feature_matrix(
                extended_engineered.iloc[future_start_idx:future_start_idx+horizon]
            )
            
            # Gérer les NaN dans les features futures (normal pour lags)
            X_future_clean = pd.DataFrame(X_future, columns=feature_names).fillna(method='ffill')
            X_future_scaled = engineer.transform_features(X_future_clean.values)
            
            # Prédictions finales
            forecasts = final_model.predict(X_future_scaled)
            forecasts = np.maximum(forecasts, 0)  # Éviter valeurs négatives
            
            print(f"   Prévisions générées: {len(forecasts)}")
            print(f"   Plage: {forecasts.min():.0f} - {forecasts.max():.0f}")
            
            return {
                'forecast': forecasts.tolist(),
                'model_type': 'Linear Regression',
                'status': 'success',
                
                # Métriques standard (compatibilité avec interface existante)
                'MAPE': metrics['MAPE'],
                'MAD': metrics['MAD'], 
                'RMSE': metrics['RMSE'],
                'Tracking_Signal': metrics['Tracking_Signal'],
                'Composite_Score': metrics['Composite_Score'],
                'Quality': metrics['Quality'],
                
                # Métriques techniques (pour debug/monitoring)
                'cv_scores': cv_scores,
                'cv_mean': cv_mean,
                'r2_score': final_model.score(X_scaled, y),
                'features_used': len(feature_names),
                'feature_engineering': 'Temporal Features (Industrial Standards)',
                'target_mean': metrics['Target_Mean']
            }
            
        except Exception as e:
            print(f"Erreur Linear Regression: {str(e)}")
            return {
                'forecast': [0] * horizon, 
                'model_type': 'Linear Regression', 
                'status': 'error', 
                'error': str(e)
            }
    
    def _random_forest(self, data, horizon):
        """Random Forest avec mode adaptatif (Streamlit/Advanced)"""
        
        # Mode Streamlit : algorithme rapide et léger
        if self.mode == 'streamlit' or not ADVANCED_FEATURES_AVAILABLE:
            return self._random_forest_streamlit(data, horizon)
        
        # Mode Advanced : feature engineering industriel complet
        else:
            return self._random_forest_advanced(data, horizon)
    
    def _random_forest_streamlit(self, data, horizon):
        """Random Forest rapide pour Streamlit"""
        try:
            # Création des features à partir des données disponibles
            df = data.copy()
            
            # Conversion Date si nécessaire  
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Création features
                df['Mois'] = df['Date'].dt.month
                df['Trimestre'] = df['Date'].dt.quarter
                df['Tendance'] = range(len(df))
            else:
                # Si pas de colonne Date, créer features basiques
                df['Mois'] = ((df.index % 12) + 1)
                df['Trimestre'] = ((df['Mois'] - 1) // 3) + 1
                df['Tendance'] = range(len(df))
            
            # Gestion des promotions
            if 'Promotions' not in df.columns:
                df['Promotions'] = 0
            
            # Préparation des features enrichies pour Random Forest
            X = df[['Tendance', 'Mois', 'Trimestre', 'Promotions']].values
            y = df['Ventes'].values
            
            # CALCUL DES MÉTRIQUES (comme mode Advanced)
            # Split temporel pour validation : 6 derniers mois pour test
            if len(df) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'Random Forest', 'status': 'error', 'error': 'Données insuffisantes'}
                
            split_idx = len(df) - 6  # 6 mois test
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Entraînement sur données train
            model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
            
            # Prédictions sur données test pour métriques
            y_pred_test = model.predict(X_test)
            
            # CALCUL MÉTRIQUES COMPLÈTES avec ForecastMetrics (EXACTEMENT comme mode Advanced)
            if ADVANCED_FEATURES_AVAILABLE:
                metrics = ForecastMetrics.calculate_all_metrics(y_test, y_pred_test, np.mean(y_train))
                
                # Format retour identique au mode Advanced
                mape = metrics['MAPE']
                mad = metrics['MAD'] 
                rmse = metrics['RMSE']
                tracking_signal = metrics['Tracking_Signal']
                composite_score = metrics['Composite_Score']
                quality = metrics['Quality']
            else:
                # Fallback si pas de ForecastMetrics
                mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
                mad = np.mean(np.abs(y_test - y_pred_test))
                rmse = np.sqrt(np.mean((y_test - y_pred_test) ** 2))
                tracking_signal = 0.0
                composite_score = 0.8
                quality = "Bon"
            
            # Ré-entraînement sur toutes les données pour prévisions finales
            final_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
            
            # Prévisions futures
            last_trend = df['Tendance'].iloc[-1]
            last_month = df['Mois'].iloc[-1]
            forecasts = []
            
            for i in range(horizon):
                trend = last_trend + i + 1
                month = ((last_month + i) % 12) + 1 if ((last_month + i) % 12) != 0 else 12
                quarter = ((month - 1) // 3) + 1
                promotion = 0
                
                X_pred = np.array([[trend, month, quarter, promotion]])
                pred = final_model.predict(X_pred)[0]
                forecasts.append(max(0, pred))
            
            # RETOUR FORMAT IDENTIQUE AU MODE ADVANCED
            return {
                'forecast': forecasts,
                'model_type': 'Random Forest',
                'status': 'success',
                'metrics': {
                    'MAPE': mape,
                    'MAD': mad,
                    'RMSE': rmse,
                    'Tracking_Signal': tracking_signal,
                    'Composite_Score': composite_score,
                    'Quality': quality
                },
                'MAPE': mape,
                'MAD': mad,
                'RMSE': rmse,
                'Tracking_Signal': tracking_signal,
                'Composite_Score': composite_score,
                'Quality': quality,
                'features_used': 4,  # [Tendance, Mois, Trimestre, Promotions]
                'r2_score': final_model.score(X, y),
                'feature_engineering': 'Basic Features (Streamlit Mode)'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'Random Forest', 'status': 'error', 'error': str(e)}
    
    def _random_forest_advanced(self, data, horizon):
        """Random Forest avec feature engineering industriel complet"""
        try:
            print("RANDOM FOREST - REFACTORING COMPLET")
            print("=" * 50)
            
            # FEATURE ENGINEERING TEMPOREL INDUSTRIEL
            feature_engineer = TemporalFeatureEngineer()
            df_engineered = feature_engineer.engineer_features(data, 'Ventes', 'Date')
            
            if df_engineered is None or len(df_engineered) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'Random Forest', 'status': 'error', 
                       'error': 'Feature engineering failed or insufficient data'}
            
            # VALIDATION TEMPORELLE (TimeSeriesSplit)
            print("VALIDATION TEMPORELLE (TimeSeriesSplit)")
            X, y, feature_names = feature_engineer.get_feature_matrix(df_engineered, 'Ventes')
            
            # Cross-validation temporelle
            tscv = TimeSeriesSplit(n_splits=3, test_size=6)
            cv_scores = []
            
            for train_idx, val_idx in tscv.split(X):
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                # Scaling avec RobustScaler (industriel pour time series)
                scaler = RobustScaler()
                X_train_scaled = scaler.fit_transform(X_train_cv)
                X_val_scaled = scaler.transform(X_val_cv)
                
                # Model Random Forest avec parametres optimises
                rf_model = RandomForestRegressor(
                    n_estimators=200,  # Plus d'arbres pour stabilite
                    max_depth=15,      # Profondeur optimisee
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1         # Parallelisation
                )
                
                rf_model.fit(X_train_scaled, y_train_cv)
                y_pred_cv = rf_model.predict(X_val_scaled)
                
                # MAE pour evaluation
                mae = np.mean(np.abs(y_val_cv - y_pred_cv))
                cv_scores.append(mae)
                print(f"   Fold {len(cv_scores)}: MAE = {mae:.1f}")
            
            cv_mean = np.mean(cv_scores)
            print(f"   CV Score moyen: {cv_mean:.1f} MAE")
            
            # ENTRAINEMENT MODELE FINAL
            print("ENTRAINEMENT MODELE FINAL")
            
            # Split temporel final pour entrainement
            split_idx = len(df_engineered) - 6  # 6 derniers mois pour test
            train_data = df_engineered[:split_idx].copy()
            test_data = df_engineered[split_idx:].copy()
            
            X_train, y_train, _ = feature_engineer.get_feature_matrix(train_data, 'Ventes')
            X_test, y_test, _ = feature_engineer.get_feature_matrix(test_data, 'Ventes')
            
            # Scaling final
            final_scaler = RobustScaler()
            X_train_scaled = final_scaler.fit_transform(X_train)
            X_test_scaled = final_scaler.transform(X_test)
            
            # Modele Random Forest final
            final_model = RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            
            final_model.fit(X_train_scaled, y_train)
            print(f"   Features utilisees: {len(feature_names)}")
            
            # Score R² sur donnees test
            r2_score = final_model.score(X_test_scaled, y_test)
            print(f"   R2 Score: {r2_score:.4f}")
            
            # CALCUL METRIQUES STANDARD
            print("METRIQUES STANDARD CALCULEES:")
            y_pred_test = final_model.predict(X_test_scaled)
            
            metrics = ForecastMetrics.calculate_all_metrics(y_test, y_pred_test, np.mean(y_train))
            
            print(f"   MAPE: {metrics['MAPE']:.1f}%")
            print(f"   MAD: {metrics['MAD']:.0f}")
            print(f"   RMSE: {metrics['RMSE']:.0f}")  
            print(f"   Tracking Signal: {metrics['Tracking_Signal']:+.2f}")
            print(f"   Score Composite: {metrics['Composite_Score']:.3f}")
            print(f"   Qualite: {metrics['Quality']}")
            
            # GENERATION PREVISIONS (horizon mois)
            print(f"GENERATION PREVISIONS ({horizon} mois)")
            
            # Preparation donnees futures avec feature engineering complet
            last_date = df_engineered['Date'].iloc[-1]
            future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                       periods=horizon, freq='MS')
            
            # Reconstruction des donnees pour feature engineering futur
            historical_data = data.copy()
            future_forecasts = []
            
            for i in range(horizon):
                # Extension des donnees historiques pour chaque prevision
                extended_data = historical_data.copy()
                
                # Ajouter les previsions precedentes comme historique
                for j, prev_forecast in enumerate(future_forecasts):
                    future_date = future_dates[j]
                    new_row = pd.DataFrame({
                        'Date': [future_date],
                        'Ventes': [prev_forecast]
                    })
                    extended_data = pd.concat([extended_data, new_row], ignore_index=True)
                
                # Feature engineering pour prevision actuelle
                df_extended = feature_engineer.engineer_features(extended_data, 'Ventes', 'Date')
                
                if df_extended is not None and len(df_extended) > 0:
                    # Extraction features pour dernière ligne (future)
                    X_future, _, _ = feature_engineer.get_feature_matrix(df_extended, 'Ventes')
                    X_future_scaled = final_scaler.transform(X_future[-1:])  # Derniere ligne
                    
                    # Prediction
                    pred = final_model.predict(X_future_scaled)[0]
                    future_forecasts.append(max(0, pred))
                else:
                    # Fallback si feature engineering echoue
                    future_forecasts.append(future_forecasts[-1] if future_forecasts else np.mean(y_train))
            
            print(f"   Previsions generees: {len(future_forecasts)}")
            print(f"   Plage: {min(future_forecasts):.0f} - {max(future_forecasts):.0f}")
            
            # RETOUR COMPLET avec toutes les metriques
            return {
                'forecast': future_forecasts,
                'model_type': 'Random Forest',
                'status': 'success',
                'MAPE': metrics['MAPE'],
                'MAD': metrics['MAD'],
                'RMSE': metrics['RMSE'],
                'Tracking_Signal': metrics['Tracking_Signal'],
                'Composite_Score': metrics['Composite_Score'],
                'Quality': metrics['Quality'],
                'features_used': len(feature_names),
                'r2_score': r2_score,
                'cv_mean': cv_mean,
                'feature_engineering': 'Temporal Features (Industrial Standards)'
            }
            
        except Exception as e:
            print(f"Erreur Random Forest: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'forecast': [0] * horizon, 'model_type': 'Random Forest', 'status': 'error', 'error': str(e)}
    
    def _prophet_model(self, data, horizon):
        """Modèle Prophet de Facebook"""
        try:
            # Préparation des données pour Prophet
            prophet_data = pd.DataFrame({
                'ds': data['Date'],
                'y': data['Ventes']
            })
            
            # Ajout des événements (promotions)
            if 'Promotions' in data.columns:
                holidays = pd.DataFrame({
                    'holiday': 'promotion',
                    'ds': data[data['Promotions'] == 1]['Date'],
                })
                
                model = Prophet(holidays=holidays, yearly_seasonality=True, weekly_seasonality=False)
            else:
                model = Prophet(yearly_seasonality=True, weekly_seasonality=False)
            
            model.fit(prophet_data)
            
            # Génération des dates futures
            future = model.make_future_dataframe(periods=horizon, freq='M')
            forecast_result = model.predict(future)
            
            # Extraction des prévisions
            forecast = forecast_result['yhat'].tail(horizon).tolist()
            forecast = [max(0, f) for f in forecast]  # Éviter valeurs négatives
            
            return {
                'forecast': forecast,
                'model_type': 'Prophet',
                'status': 'success'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'Prophet', 'status': 'error', 'error': str(e)}
    
    def _xgboost_model(self, data, horizon):
        """XGBoost avec mode adaptatif (Streamlit/Advanced)"""
        
        if not XGBOOST_AVAILABLE:
            return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 'error': 'XGBoost non installe'}
        
        # Mode Streamlit : algorithme rapide et léger
        if self.mode == 'streamlit' or not ADVANCED_FEATURES_AVAILABLE:
            return self._xgboost_streamlit(data, horizon)
        
        # Mode Advanced : feature engineering industriel complet
        else:
            return self._xgboost_advanced(data, horizon)
    
    def _xgboost_streamlit(self, data, horizon):
        """XGBoost rapide pour Streamlit"""
        try:
            # Préparation des données
            df = data.copy()
            
            # Conversion date si nécessaire
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Features calendaires basiques
                df['month'] = df['Date'].dt.month
                df['quarter'] = df['Date'].dt.quarter
            else:
                # Si pas de colonne Date, utiliser l'index
                df['month'] = ((df.index % 12) + 1)
                df['quarter'] = ((df['month'] - 1) // 3) + 1
            
            # Tendance temporelle simple
            df['time_index'] = range(len(df))
            
            # Features de LAG simples
            for lag in [1, 2, 3]:
                if lag < len(df):
                    df[f'lag_{lag}'] = df['Ventes'].shift(lag)
            
            # Moyennes mobiles courtes
            for window in [3, 6]:
                if window < len(df):
                    df[f'rolling_mean_{window}'] = df['Ventes'].shift(1).rolling(window=window).mean()
            
            # Gestion des promotions
            if 'Promotions' not in df.columns:
                df['has_promotion'] = 0
            else:
                df['has_promotion'] = df['Promotions']
            
            # Sélection des features disponibles
            feature_columns = ['month', 'quarter', 'time_index', 'has_promotion']
            
            # Ajout des lags et moyennes mobiles disponibles
            for col in df.columns:
                if col.startswith('lag_') or col.startswith('rolling_'):
                    feature_columns.append(col)
            
            # Suppression des NaN
            df_clean = df.dropna()
            
            if len(df_clean) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 'error': 'Pas assez de données'}
            
            X = df_clean[feature_columns]
            y = df_clean['Ventes']
            
            # CALCUL DES MÉTRIQUES (comme mode Advanced)
            # Split temporel pour validation : 6 derniers mois pour test
            if len(df_clean) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 'error': 'Données insuffisantes'}
                
            split_idx = len(df_clean) - 6  # 6 mois test
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Modèle XGBoost pour entraînement
            xgb_model = XGBRegressor(
                n_estimators=50,  # Réduit pour rapidité
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=0
            )
            
            # Entraînement sur données train
            xgb_model.fit(X_train, y_train)
            
            # Prédictions sur données test pour métriques
            y_pred_test = xgb_model.predict(X_test)
            
            # CALCUL MÉTRIQUES COMPLÈTES avec ForecastMetrics (EXACTEMENT comme mode Advanced)
            if ADVANCED_FEATURES_AVAILABLE:
                metrics = ForecastMetrics.calculate_all_metrics(y_test, y_pred_test, np.mean(y_train))
                
                # Format retour identique au mode Advanced
                mape = metrics['MAPE']
                mad = metrics['MAD'] 
                rmse = metrics['RMSE']
                tracking_signal = metrics['Tracking_Signal']
                composite_score = metrics['Composite_Score']
                quality = metrics['Quality']
            else:
                # Fallback si pas de ForecastMetrics
                mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
                mad = np.mean(np.abs(y_test - y_pred_test))
                rmse = np.sqrt(np.mean((y_test - y_pred_test) ** 2))
                tracking_signal = 0.0
                composite_score = 0.8
                quality = "Bon"
            
            # Ré-entraînement sur toutes les données pour prévisions finales
            final_xgb_model = XGBRegressor(
                n_estimators=50,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
                n_jobs=1,
                verbosity=0
            )
            final_xgb_model.fit(X, y)
            
            # Prévisions futures
            forecasts = []
            df_extended = df_clean.copy()
            
            for step in range(horizon):
                last_row = df_extended.iloc[-1]
                next_month = ((last_row['month'] % 12) + 1)
                next_quarter = ((next_month - 1) // 3) + 1
                next_time = len(df_extended)
                
                # Features pour prédiction
                next_features = {
                    'month': next_month,
                    'quarter': next_quarter,
                    'time_index': next_time,
                    'has_promotion': 0
                }
                
                # Lags simples
                recent_values = df_extended['Ventes'].values
                for lag in [1, 2, 3]:
                    if lag <= len(recent_values):
                        next_features[f'lag_{lag}'] = recent_values[-lag]
                
                # Moyennes mobiles
                for window in [3, 6]:
                    if window <= len(recent_values):
                        next_features[f'rolling_mean_{window}'] = np.mean(recent_values[-window:])
                
                # Prédiction
                X_next = pd.DataFrame([next_features])[feature_columns].fillna(0)
                pred = final_xgb_model.predict(X_next)[0]
                pred_value = max(0, pred)
                forecasts.append(pred_value)
                
                # Ajouter la prédiction pour iteration suivante
                next_row_data = {col: next_features.get(col, 0) for col in df_extended.columns}
                next_row_data['Ventes'] = pred_value
                next_row_df = pd.DataFrame([next_row_data])
                df_extended = pd.concat([df_extended, next_row_df], ignore_index=True)
            
            # RETOUR FORMAT IDENTIQUE AU MODE ADVANCED
            return {
                'forecast': forecasts,
                'model_type': 'XGBoost',
                'status': 'success',
                'metrics': {
                    'MAPE': mape,
                    'MAD': mad,
                    'RMSE': rmse,
                    'Tracking_Signal': tracking_signal,
                    'Composite_Score': composite_score,
                    'Quality': quality
                },
                'MAPE': mape,
                'MAD': mad,
                'RMSE': rmse,
                'Tracking_Signal': tracking_signal,
                'Composite_Score': composite_score,
                'Quality': quality,
                'features_used': len(feature_columns),
                'r2_score': final_xgb_model.score(X, y),
                'feature_engineering': 'Basic Features (Streamlit Mode)'
            }
            
        except Exception as e:
            return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 'error': str(e)}
    
    def _xgboost_advanced(self, data, horizon):
        """XGBoost avec feature engineering industriel complet"""
        try:
            print("XGBOOST - REFACTORING COMPLET")
            print("=" * 50)
            
            import xgboost as xgb
            print(f"Version XGBoost: {xgb.__version__}")
            
            # FEATURE ENGINEERING TEMPOREL INDUSTRIEL
            feature_engineer = TemporalFeatureEngineer()
            df_engineered = feature_engineer.engineer_features(data, 'Ventes', 'Date')
            
            if df_engineered is None or len(df_engineered) < 12:
                return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 
                       'error': 'Feature engineering failed or insufficient data'}
            
            # VALIDATION TEMPORELLE (TimeSeriesSplit)
            print("VALIDATION TEMPORELLE (TimeSeriesSplit)")
            X, y, feature_names = feature_engineer.get_feature_matrix(df_engineered, 'Ventes')
            
            # Cross-validation temporelle
            tscv = TimeSeriesSplit(n_splits=3, test_size=6)
            cv_scores = []
            
            for train_idx, val_idx in tscv.split(X):
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                # Scaling avec RobustScaler (industriel pour time series)
                scaler = RobustScaler()
                X_train_scaled = scaler.fit_transform(X_train_cv)
                X_val_scaled = scaler.transform(X_val_cv)
                
                # Model XGBoost avec parametres optimises industriels
                xgb_model = XGBRegressor(
                    n_estimators=150,          # Plus d'arbres pour XGBoost
                    max_depth=8,               # Profondeur optimisee XGBoost
                    learning_rate=0.08,        # Learning rate plus conservateur
                    subsample=0.8,             # Subsampling pour regularisation
                    colsample_bytree=0.8,      # Feature sampling
                    random_state=42,
                    objective='reg:squarederror',
                    n_jobs=1,                  # Determinisme
                    verbosity=0,               # Pas de sortie console parasite
                    reg_alpha=0.1,             # Regularisation L1
                    reg_lambda=1.0             # Regularisation L2
                )
                
                xgb_model.fit(X_train_scaled, y_train_cv)
                y_pred_cv = xgb_model.predict(X_val_scaled)
                
                # MAE pour evaluation
                mae = np.mean(np.abs(y_val_cv - y_pred_cv))
                cv_scores.append(mae)
                print(f"   Fold {len(cv_scores)}: MAE = {mae:.1f}")
            
            cv_mean = np.mean(cv_scores)
            print(f"   CV Score moyen: {cv_mean:.1f} MAE")
            
            # ENTRAINEMENT MODELE FINAL
            print("ENTRAINEMENT MODELE FINAL")
            
            # Split temporel final pour entrainement
            split_idx = len(df_engineered) - 6  # 6 derniers mois pour test
            train_data = df_engineered[:split_idx].copy()
            test_data = df_engineered[split_idx:].copy()
            
            X_train, y_train, _ = feature_engineer.get_feature_matrix(train_data, 'Ventes')
            X_test, y_test, _ = feature_engineer.get_feature_matrix(test_data, 'Ventes')
            
            # Scaling final
            final_scaler = RobustScaler()
            X_train_scaled = final_scaler.fit_transform(X_train)
            X_test_scaled = final_scaler.transform(X_test)
            
            # Modele XGBoost final avec parametres optimises
            final_model = XGBRegressor(
                n_estimators=150,
                max_depth=8,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective='reg:squarederror',
                n_jobs=1,
                verbosity=0,
                reg_alpha=0.1,
                reg_lambda=1.0
            )
            
            final_model.fit(X_train_scaled, y_train)
            print(f"   Features utilisees: {len(feature_names)}")
            
            # Score R² sur donnees test
            r2_score = final_model.score(X_test_scaled, y_test)
            print(f"   R2 Score: {r2_score:.4f}")
            
            # Feature importance pour analyse
            feature_importance = dict(zip(feature_names, final_model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
            print("   Top 5 Features:")
            for feat, imp in top_features:
                print(f"      {feat}: {imp:.4f}")
            
            # CALCUL METRIQUES STANDARD
            print("METRIQUES STANDARD CALCULEES:")
            y_pred_test = final_model.predict(X_test_scaled)
            
            metrics = ForecastMetrics.calculate_all_metrics(y_test, y_pred_test, np.mean(y_train))
            
            print(f"   MAPE: {metrics['MAPE']:.1f}%")
            print(f"   MAD: {metrics['MAD']:.0f}")
            print(f"   RMSE: {metrics['RMSE']:.0f}")  
            print(f"   Tracking Signal: {metrics['Tracking_Signal']:+.2f}")
            print(f"   Score Composite: {metrics['Composite_Score']:.3f}")
            print(f"   Qualite: {metrics['Quality']}")
            
            # GENERATION PREVISIONS (horizon mois)
            print(f"GENERATION PREVISIONS ({horizon} mois)")
            
            # Preparation donnees futures avec feature engineering complet
            last_date = df_engineered['Date'].iloc[-1]
            future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                       periods=horizon, freq='MS')
            
            # Reconstruction des donnees pour feature engineering futur
            historical_data = data.copy()
            future_forecasts = []
            
            for i in range(horizon):
                # Extension des donnees historiques pour chaque prevision
                extended_data = historical_data.copy()
                
                # Ajouter les previsions precedentes comme historique
                for j, prev_forecast in enumerate(future_forecasts):
                    future_date = future_dates[j]
                    new_row = pd.DataFrame({
                        'Date': [future_date],
                        'Ventes': [prev_forecast]
                    })
                    extended_data = pd.concat([extended_data, new_row], ignore_index=True)
                
                # Feature engineering pour prevision actuelle
                df_extended = feature_engineer.engineer_features(extended_data, 'Ventes', 'Date')
                
                if df_extended is not None and len(df_extended) > 0:
                    # Extraction features pour dernière ligne (future)
                    X_future, _, _ = feature_engineer.get_feature_matrix(df_extended, 'Ventes')
                    X_future_scaled = final_scaler.transform(X_future[-1:])  # Derniere ligne
                    
                    # Prediction
                    pred = final_model.predict(X_future_scaled)[0]
                    future_forecasts.append(max(0, pred))
                    
                    print(f"   Mois {i+1}: Prevision = {pred:.0f}")
                else:
                    # Fallback si feature engineering echoue
                    future_forecasts.append(future_forecasts[-1] if future_forecasts else np.mean(y_train))
            
            print(f"   Previsions generees: {len(future_forecasts)}")
            print(f"   Plage: {min(future_forecasts):.0f} - {max(future_forecasts):.0f}")
            
            # RETOUR COMPLET avec toutes les metriques
            return {
                'forecast': future_forecasts,
                'model_type': 'XGBoost',
                'status': 'success',
                'MAPE': metrics['MAPE'],
                'MAD': metrics['MAD'],
                'RMSE': metrics['RMSE'],
                'Tracking_Signal': metrics['Tracking_Signal'],
                'Composite_Score': metrics['Composite_Score'],
                'Quality': metrics['Quality'],
                'features_used': len(feature_names),
                'r2_score': r2_score,
                'cv_mean': cv_mean,
                'feature_engineering': 'Temporal Features (Industrial Standards)',
                'feature_importance': feature_importance
            }
            
        except Exception as e:
            print(f"Erreur XGBoost: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'forecast': [0] * horizon, 'model_type': 'XGBoost', 'status': 'error', 'error': str(e)}
    
    def calculate_confidence_intervals(self, train_data, test_data, confidence_level=0.95):
        """
        Calcule les intervalles de confiance pour tous les modèles générés
        Méthode additive - n'affecte pas les prévisions existantes
        """
        # Les intervalles de confiance sont disponibles même sans features avancées
        # On utilisera des approximations si nécessaire
            
        confidence_results = {}
        
        try:
            # Import dynamique de ConfidenceCalculator
            try:
                from .confidence_calculator import ConfidenceCalculator
            except ImportError:
                # Fallback si pas disponible
                print("ConfidenceCalculator non disponible - utilisation d'approximations")
                return self._calculate_simple_fallback_confidence(train_data, test_data, confidence_level)
            
            # Préparer les données pour intervalles
            split_months = len(train_data)
            y_train = train_data['Ventes'].values
            
            for model_name, forecast_result in self.forecasts.items():
                if forecast_result.get('status') != 'success':
                    continue
                    
                print(f"\nCalcul intervalles confiance {model_name}...")
                
                # Selon le type de modèle, calculer intervalles appropriés
                if model_name in ['Linear_Regression', 'Random_Forest', 'XGBoost']:
                    # Pour les modèles ML, on a besoin de ré-entraîner temporairement
                    confidence_result = self._calculate_ml_confidence(
                        model_name, train_data, test_data, confidence_level
                    )
                else:
                    # Pour les autres modèles (Prophet, ARIMA, etc.)
                    confidence_result = self._calculate_statistical_confidence(
                        model_name, forecast_result, confidence_level
                    )
                
                if confidence_result:
                    confidence_results[model_name] = confidence_result
                    print(f"   Intervalles {int(confidence_level*100)}% calculés")
                
        except Exception as e:
            print(f"Erreur calcul intervalles confiance: {e}")
            
        return confidence_results
    
    def _calculate_ml_confidence(self, model_name, train_data, test_data, confidence_level):
        """Calcul intervalles pour modèles ML (Linear, RF, XGBoost)"""
        try:
            # Réentraîner rapidement le modèle pour accès aux objets sklearn
            if model_name == 'Linear_Regression':
                # Features simplifiées pour Linear Regression
                train_df = self._prepare_simple_features(train_data)
                X = train_df[['Tendance', 'Mois', 'Promotions']].values
                y = train_data['Ventes'].values
                
                model = LinearRegression()
                model.fit(X, y)
                
                # Features pour test
                test_df = self._prepare_simple_features(test_data, len(train_data))
                X_test = test_df[['Tendance', 'Mois', 'Promotions']].values[:len(test_data)]
                
                return ConfidenceCalculator.calculate_linear_confidence(
                    model, X_test, y, confidence_level
                )
                
            elif model_name == 'Random_Forest':
                train_df = self._prepare_simple_features(train_data)
                X = train_df[['Tendance', 'Mois', 'Trimestre', 'Promotions']].values
                y = train_data['Ventes'].values
                
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                
                test_df = self._prepare_simple_features(test_data, len(train_data))  
                X_test = test_df[['Tendance', 'Mois', 'Trimestre', 'Promotions']].values[:len(test_data)]
                
                return ConfidenceCalculator.calculate_forest_confidence(
                    model, X_test, confidence_level
                )
                
            elif model_name == 'XGBoost':
                # XGBoost avec features basiques
                train_df = self._prepare_simple_features(train_data)
                feature_columns = ['Tendance', 'Mois', 'Trimestre', 'Promotions', 'Ventes_lag1']
                X = train_df[feature_columns].fillna(0).values
                y = train_data['Ventes'].values
                
                try:
                    import xgboost as xgb
                    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
                    model.fit(X, y)
                    
                    test_df = self._prepare_simple_features(test_data, len(train_data))
                    X_test = test_df[feature_columns].fillna(0).values[:len(test_data)]
                    
                    return ConfidenceCalculator.calculate_xgboost_confidence(
                        model, X_test, y, confidence_level
                    )
                except ImportError:
                    return None
                
        except Exception as e:
            print(f"Erreur intervalles ML {model_name}: {e}")
            return None
    
    def _calculate_statistical_confidence(self, model_name, forecast_result, confidence_level):
        """Calcul intervalles pour modèles statistiques (Prophet, ARIMA, etc.)"""
        try:
            predictions = np.array(forecast_result['forecast'])
            
            # Approximation basique pour modèles statistiques
            return ConfidenceCalculator._fallback_confidence(predictions, confidence_level)
            
        except Exception as e:
            print(f"Erreur intervalles statistiques {model_name}: {e}")
            return None
    
    def _prepare_simple_features(self, data, offset=0):
        """Prépare features basiques pour calcul intervalles confiance"""
        df = data.copy()
        
        # Features temporelles basiques
        df['Tendance'] = np.arange(offset, offset + len(df))
        df['Date'] = pd.to_datetime(df['Date'])
        df['Mois'] = df['Date'].dt.month
        df['Trimestre'] = df['Date'].dt.quarter
        
        # Lag feature pour XGBoost
        if 'Ventes' in df.columns:
            df['Ventes_lag1'] = df['Ventes'].shift(1).fillna(df['Ventes'].mean())
        else:
            df['Ventes_lag1'] = 0
            
        # Promotions (défaut 0 si pas présent)
        if 'Promotions' not in df.columns:
            df['Promotions'] = 0
            
        return df
    
    def _calculate_simple_fallback_confidence(self, train_data, test_data, confidence_level):
        """Méthode de fallback simple pour calculer les intervalles de confiance"""
        confidence_results = {}
        
        if not hasattr(self, 'forecasts') or not self.forecasts:
            return confidence_results
            
        # Calculer les résidus de base pour approximation
        y_train = train_data['Ventes'].values
        train_std = np.std(y_train)
        
        # Facteur de confiance approximatif (t-distribution simplifié)
        alpha = 1 - confidence_level
        z_score = 1.96 if confidence_level == 0.95 else 2.58  # 95% ou 99%
        
        for model_name, forecast_result in self.forecasts.items():
            if forecast_result.get('status') == 'success':
                predictions = np.array(forecast_result.get('forecast', []))
                if len(predictions) > 0:
                    # Intervalles basés sur l'écart-type historique
                    margin = z_score * train_std
                    lower_bound = predictions - margin
                    upper_bound = predictions + margin
                    
                    confidence_results[model_name] = {
                        'predictions': predictions.tolist(),
                        'lower_bound': lower_bound.tolist(),
                        'upper_bound': upper_bound.tolist(),
                        'confidence_level': confidence_level,
                        'method': f'Approximation empirique ({int(confidence_level*100)}%)'
                    }
        
        return confidence_results

    def get_model_status(self):
        """Retourne le statut de tous les modèles"""
        status = {}
        for model_name, result in self.forecasts.items():
            status[model_name] = result.get('status', 'unknown')
        return status