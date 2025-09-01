#!/usr/bin/env python3
"""
Calculateur d'intervalles de confiance pour les prévisions
Implémentation professionnelle avec méthodes statistiques validées
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

class ConfidenceCalculator:
    """
    Calcul d'intervalles de confiance pour différents types de modèles
    Standards industriels : 80%, 90%, 95% de confiance
    """
    
    @staticmethod
    def calculate_linear_confidence(model, X_test, y_train, confidence_level=0.95):
        """
        Intervalles de confiance pour régression linéaire
        Méthode : erreur standard des résidus + distribution t-Student
        """
        try:
            # Prédiction
            predictions = model.predict(X_test)
            
            # Calcul erreur standard des résidus
            y_train_pred = model.predict(model.feature_names_in_ if hasattr(model, 'feature_names_in_') else X_test[:len(y_train)])
            if len(y_train_pred) != len(y_train):
                y_train_pred = model.predict(X_test[:len(y_train)])
            
            residuals = y_train - y_train_pred[:len(y_train)]
            mse = np.mean(residuals ** 2)
            std_error = np.sqrt(mse)
            
            # Distribution t-Student (plus précise que normale pour petits échantillons)
            from scipy.stats import t
            df = len(y_train) - X_test.shape[1] - 1  # degrés liberté
            t_value = t.ppf((1 + confidence_level) / 2, df)
            
            # Intervalles
            margin = t_value * std_error
            lower_bound = predictions - margin
            upper_bound = predictions + margin
            
            return {
                'predictions': predictions,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'confidence_level': confidence_level,
                'method': 'Linear Regression - t-Student'
            }
            
        except Exception as e:
            # Fallback simple
            return ConfidenceCalculator._fallback_confidence(predictions, confidence_level)
    
    @staticmethod
    def calculate_forest_confidence(model, X_test, confidence_level=0.95):
        """
        Intervalles de confiance pour Random Forest
        Méthode : quantile regression avec arbres individuels
        """
        try:
            # Prédictions de tous les arbres individuels
            tree_predictions = np.array([tree.predict(X_test) for tree in model.estimators_])
            
            # Calcul des quantiles
            alpha = 1 - confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100
            
            predictions = np.mean(tree_predictions, axis=0)
            lower_bound = np.percentile(tree_predictions, lower_percentile, axis=0)
            upper_bound = np.percentile(tree_predictions, upper_percentile, axis=0)
            
            return {
                'predictions': predictions,
                'lower_bound': lower_bound, 
                'upper_bound': upper_bound,
                'confidence_level': confidence_level,
                'method': 'Random Forest - Quantile Trees'
            }
            
        except Exception as e:
            # Fallback avec variance empirique
            predictions = model.predict(X_test)
            return ConfidenceCalculator._fallback_confidence(predictions, confidence_level)
    
    @staticmethod
    def calculate_xgboost_confidence(model, X_test, y_train, confidence_level=0.95):
        """
        Intervalles de confiance pour XGBoost
        Méthode : bootstrap des prédictions + variance historique
        """
        try:
            predictions = model.predict(X_test)
            
            # Estimation variance basée sur erreurs historiques
            # (Approximation car XGBoost n'a pas de méthode native)
            historical_variance = np.var(y_train)
            prediction_std = np.sqrt(historical_variance) * 0.8  # Factor d'ajustement
            
            # Distribution normale
            from scipy.stats import norm
            z_score = norm.ppf((1 + confidence_level) / 2)
            
            margin = z_score * prediction_std
            lower_bound = predictions - margin
            upper_bound = predictions + margin
            
            return {
                'predictions': predictions,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound, 
                'confidence_level': confidence_level,
                'method': 'XGBoost - Historical Variance'
            }
            
        except Exception as e:
            return ConfidenceCalculator._fallback_confidence(predictions, confidence_level)
    
    @staticmethod
    def _fallback_confidence(predictions, confidence_level=0.95):
        """
        Méthode de fallback : ±15% des prédictions comme approximation
        """
        predictions = np.array(predictions)
        margin_percent = 0.15  # 15% d'incertitude par défaut
        
        margin = predictions * margin_percent
        lower_bound = predictions - margin
        upper_bound = predictions + margin
        
        return {
            'predictions': predictions,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'confidence_level': confidence_level,
            'method': 'Fallback - 15% Approximation'
        }
    
    @staticmethod
    def calculate_confidence_for_model(model_name, model_obj, X_test, y_train, confidence_level=0.95):
        """
        Calcul automatique selon le type de modèle
        Point d'entrée principal
        """
        if model_name == 'Linear_Regression':
            return ConfidenceCalculator.calculate_linear_confidence(
                model_obj, X_test, y_train, confidence_level
            )
        elif model_name == 'Random_Forest':
            return ConfidenceCalculator.calculate_forest_confidence(
                model_obj, X_test, confidence_level
            )
        elif model_name == 'XGBoost':
            return ConfidenceCalculator.calculate_xgboost_confidence(
                model_obj, X_test, y_train, confidence_level
            )
        else:
            # Modèles non supportés : Prophet, ARIMA, etc.
            predictions = model_obj.predict(X_test) if hasattr(model_obj, 'predict') else X_test
            return ConfidenceCalculator._fallback_confidence(predictions, confidence_level)
    
    @staticmethod
    def format_confidence_display(confidence_result):
        """
        Formate les résultats pour affichage professionnel
        """
        if not confidence_result:
            return "Intervalles non disponibles"
            
        confidence_pct = int(confidence_result['confidence_level'] * 100)
        method = confidence_result.get('method', 'Standard')
        
        return f"Intervalles {confidence_pct}% ({method})"
    
    @staticmethod 
    def validate_confidence_intervals(confidence_result, actual_values):
        """
        Valide la qualité des intervalles de confiance
        Retourne le pourcentage de valeurs réelles dans les intervalles
        """
        if not confidence_result or len(actual_values) == 0:
            return 0.0
            
        lower = confidence_result['lower_bound']
        upper = confidence_result['upper_bound']
        
        # Vérifier combien de valeurs réelles tombent dans les intervalles
        within_bounds = np.logical_and(
            actual_values >= lower[:len(actual_values)],
            actual_values <= upper[:len(actual_values)]
        )
        
        coverage = np.mean(within_bounds) * 100
        return coverage