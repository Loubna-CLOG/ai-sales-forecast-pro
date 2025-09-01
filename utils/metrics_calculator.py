"""
Calculateur de métriques standard pour forecasting
MAPE, MAD, RMSE, Tracking Signal, Score Composite
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

class ForecastMetrics:
    """
    Calcul des métriques standard pour évaluation modèles de prévision
    Standards industriels : MAPE, MAD, RMSE, Tracking Signal
    """
    
    @staticmethod
    def calculate_mape(y_true, y_pred):
        """
        Mean Absolute Percentage Error (MAPE)
        Métrique principale en forecasting - exprimée en %
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        
        # Éviter division par zéro
        mask = y_true != 0
        if not mask.any():
            return 100.0  # Si toutes les valeurs sont 0, MAPE = 100%
            
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return float(mape)
    
    @staticmethod
    def calculate_mad(y_true, y_pred):
        """
        Mean Absolute Deviation (MAD)
        Mesure de la dispersion moyenne des erreurs
        """
        return float(mean_absolute_error(y_true, y_pred))
    
    @staticmethod
    def calculate_rmse(y_true, y_pred):
        """
        Root Mean Square Error (RMSE)
        Pénalise davantage les grosses erreurs
        """
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    
    @staticmethod
    def calculate_tracking_signal(y_true, y_pred):
        """
        Tracking Signal pour détecter le biais
        TS = Somme cumulative des erreurs / MAD
        Plage acceptable : -4 à +4
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        errors = y_true - y_pred
        
        # Somme cumulative des erreurs (bias)
        cumulative_error = np.sum(errors)
        
        # MAD pour normalisation
        mad = np.mean(np.abs(errors))
        
        if mad == 0:
            return 0.0
            
        tracking_signal = cumulative_error / (mad * len(errors))
        return float(tracking_signal)
    
    @staticmethod
    def calculate_composite_score(mape, mad, rmse, tracking_signal, 
                                 target_mean=None, weights=None):
        """
        Score Composite basé sur les 4 métriques principales
        Poids par défaut : MAPE 40%, MAD 30%, TS 20%, RMSE 10%
        """
        if weights is None:
            weights = {'mape': 0.4, 'mad': 0.3, 'tracking_signal': 0.2, 'rmse': 0.1}
        
        # Normalisation des métriques (0-1, où 1 = meilleur)
        
        # 1. MAPE Score (inverse, plus c'est bas, mieux c'est)
        mape_score = max(0, 1 - (mape / 100))  # MAPE 0% = 1.0, MAPE 100% = 0.0
        
        # 2. MAD Score (normalisé par moyenne des valeurs cibles si disponible)
        if target_mean and target_mean > 0:
            mad_normalized = mad / target_mean
            mad_score = max(0, 1 - mad_normalized)
        else:
            # Fallback : considérer MAD < 10% de la moyenne comme excellent
            mad_score = max(0, 1 - (mad / (target_mean or 1000)) if target_mean else 0.8)
        
        # 3. Tracking Signal Score (idéal proche de 0, acceptable entre -2 et +2)
        ts_abs = abs(tracking_signal)
        if ts_abs <= 1:
            ts_score = 1.0  # Excellent
        elif ts_abs <= 2:
            ts_score = 0.8  # Bon
        elif ts_abs <= 4:
            ts_score = 0.5  # Acceptable
        else:
            ts_score = 0.1  # Problématique
        
        # 4. RMSE Score (similaire à MAD mais pénalise plus les grosses erreurs)
        if target_mean and target_mean > 0:
            rmse_normalized = rmse / target_mean
            rmse_score = max(0, 1 - rmse_normalized)
        else:
            rmse_score = 0.7  # Score par défaut si pas de référence
        
        # Score composite pondéré
        composite = (mape_score * weights['mape'] + 
                    mad_score * weights['mad'] + 
                    ts_score * weights['tracking_signal'] + 
                    rmse_score * weights['rmse'])
        
        return float(min(1.0, max(0.0, composite)))
    
    @classmethod
    def calculate_all_metrics(cls, y_true, y_pred, target_mean=None):
        """
        Calcule toutes les métriques d'un coup
        Returns: dict avec toutes les métriques
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calcul des métriques individuelles
        mape = cls.calculate_mape(y_true, y_pred)
        mad = cls.calculate_mad(y_true, y_pred) 
        rmse = cls.calculate_rmse(y_true, y_pred)
        tracking_signal = cls.calculate_tracking_signal(y_true, y_pred)
        
        # Target mean pour normalisation si pas fourni
        if target_mean is None:
            target_mean = np.mean(y_true)
        
        # Score composite
        composite_score = cls.calculate_composite_score(
            mape, mad, rmse, tracking_signal, target_mean
        )
        
        # Classification qualitative
        quality = cls._classify_quality(mape, composite_score)
        
        return {
            'MAPE': mape,
            'MAD': mad,
            'RMSE': rmse,
            'Tracking_Signal': tracking_signal,
            'Composite_Score': composite_score,
            'Quality': quality,
            'Target_Mean': target_mean
        }
    
    @staticmethod
    def _classify_quality(mape, composite_score):
        """
        Classification qualitative basée sur MAPE et Score Composite
        Standards industrie forecasting
        """
        if mape <= 5 and composite_score >= 0.9:
            return "Excellent"
        elif mape <= 10 and composite_score >= 0.8:
            return "Très Bon"
        elif mape <= 15 and composite_score >= 0.7:
            return "Bon"
        elif mape <= 25 and composite_score >= 0.5:
            return "Acceptable"
        else:
            return "Médiocre"
    
    @staticmethod
    def format_metrics_display(metrics):
        """
        Formate les métriques pour affichage utilisateur
        """
        return {
            'MAPE': f"{metrics['MAPE']:.1f}%",
            'MAD': f"{metrics['MAD']:.0f}",
            'RMSE': f"{metrics['RMSE']:.0f}", 
            'Tracking Signal': f"{metrics['Tracking_Signal']:+.2f}",
            'Score Composite': f"{metrics['Composite_Score']:.3f}",
            'Qualité': metrics['Quality']
        }