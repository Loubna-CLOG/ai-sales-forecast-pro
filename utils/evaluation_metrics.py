"""
Métriques d'évaluation - MAD, MAPE, Tracking Signal
"""

import numpy as np
import pandas as pd

class EvaluationMetrics:
    def __init__(self):
        self.metrics = ['MAD', 'MAPE', 'Tracking_Signal', 'RMSE']
        
    def evaluate_all_models(self, forecasts, test_data):
        """Évalue tous les modèles avec les métriques d'erreur"""
        scores = {}
        actual_values = test_data['Ventes'].values
        
        for model_name, forecast_data in forecasts.items():
            if forecast_data['status'] == 'success':
                forecast_values = forecast_data['forecast'][:len(actual_values)]
                scores[model_name] = self._calculate_metrics(actual_values, forecast_values)
            else:
                scores[model_name] = self._get_error_metrics()
                
        return scores
    
    def _calculate_metrics(self, actual, forecast):
        """Calcule toutes les métriques pour un modèle"""
        actual = np.array(actual)
        forecast = np.array(forecast)
        
        # Assurer même longueur
        min_len = min(len(actual), len(forecast))
        actual = actual[:min_len]
        forecast = forecast[:min_len]
        
        if len(actual) == 0:
            return self._get_error_metrics()
        
        # Calcul des erreurs
        errors = actual - forecast
        abs_errors = np.abs(errors)
        
        metrics = {}
        
        # 1. MAD (Mean Absolute Deviation)
        metrics['MAD'] = np.mean(abs_errors)
        
        # 2. MAPE (Mean Absolute Percentage Error)
        # Éviter division par zéro
        non_zero_actual = actual[actual != 0]
        non_zero_forecast = forecast[actual != 0]
        
        if len(non_zero_actual) > 0:
            mape = np.mean(np.abs((non_zero_actual - non_zero_forecast) / non_zero_actual)) * 100
            metrics['MAPE'] = mape
        else:
            metrics['MAPE'] = float('inf')
        
        # 3. Tracking Signal
        metrics['Tracking_Signal'] = self._calculate_tracking_signal(errors, abs_errors)
        
        # 4. RMSE (Root Mean Square Error)
        metrics['RMSE'] = np.sqrt(np.mean(errors**2))
        
        # 5. Score composite (pour classement)
        metrics['Composite_Score'] = self._calculate_composite_score(metrics)
        
        # 6. Qualité du modèle
        metrics['Quality'] = self._assess_quality(metrics)
        
        return metrics
    
    def _calculate_tracking_signal(self, errors, abs_errors):
        """Calcule le Tracking Signal (doit être entre -4 et +4)"""
        try:
            cumulative_error = np.sum(errors)
            mad = np.mean(abs_errors)
            
            if mad == 0:
                return 0
                
            # Tracking Signal conserve le signe (positif = sur-estimation, négatif = sous-estimation)
            tracking_signal = cumulative_error / mad
            return tracking_signal
            
        except:
            return float('inf')
    
    def _calculate_composite_score(self, metrics):
        """Calcule un score composite pour classer les modèles"""
        try:
            # Normalisation et pondération des métriques
            mad_score = 1 / (1 + metrics['MAD'] / 1000)  # Normalisé
            mape_score = 1 / (1 + metrics['MAPE'] / 100) if metrics['MAPE'] != float('inf') else 0
            # Pour Tracking Signal, utiliser valeur absolue car on veut pénaliser l'éloignement de 0
            tracking_score = 1 / (1 + abs(metrics['Tracking_Signal'])) if metrics['Tracking_Signal'] != float('inf') else 0
            rmse_score = 1 / (1 + metrics['RMSE'] / 1000)
            
            # Score pondéré (MAPE le plus important)
            composite = (0.4 * mape_score + 0.3 * mad_score + 0.2 * tracking_score + 0.1 * rmse_score)
            return composite
            
        except:
            return 0
    
    def _assess_quality(self, metrics):
        """Évalue la qualité du modèle basée sur les métriques"""
        if metrics['MAPE'] == float('inf') or metrics['Tracking_Signal'] == float('inf'):
            return "Mauvais"
            
        # Critères de qualité (Tracking Signal entre -4 et +4 = bon)
        if metrics['MAPE'] <= 10 and abs(metrics['Tracking_Signal']) <= 4:
            return "Excellent"
        elif metrics['MAPE'] <= 20 and abs(metrics['Tracking_Signal']) <= 6:
            return "Bon"
        elif metrics['MAPE'] <= 30 and abs(metrics['Tracking_Signal']) <= 8:
            return "Acceptable"
        else:
            return "Mauvais"
    
    def _get_error_metrics(self):
        """Retourne des métriques d'erreur par défaut"""
        return {
            'MAD': float('inf'),
            'MAPE': float('inf'),
            'Tracking_Signal': float('inf'),
            'RMSE': float('inf'),
            'Composite_Score': 0,
            'Quality': 'Erreur'
        }
    
    def rank_models(self, scores):
        """Classe les modèles par performance"""
        ranking = []
        
        for model_name, metrics in scores.items():
            ranking.append({
                'Model': model_name,
                'Score': metrics['Composite_Score'],
                'Quality': metrics['Quality'],
                'MAD': round(metrics['MAD'], 2) if metrics['MAD'] != float('inf') else 'N/A',
                'MAPE': round(metrics['MAPE'], 2) if metrics['MAPE'] != float('inf') else 'N/A',
                'Tracking_Signal': round(metrics['Tracking_Signal'], 2) if metrics['Tracking_Signal'] != float('inf') else 'N/A'
            })
        
        # Tri par score composite décroissant
        ranking.sort(key=lambda x: x['Score'], reverse=True)
        
        return ranking
    
    def get_best_model(self, scores):
        """Retourne le meilleur modèle"""
        ranking = self.rank_models(scores)
        return ranking[0] if ranking else None
    
    def interpret_metrics(self, metrics):
        """Interprète les métriques pour l'utilisateur"""
        interpretation = []
        
        # MAD
        if metrics['MAD'] != float('inf'):
            interpretation.append(f"MAD: {metrics['MAD']:.0f} - Erreur moyenne absolue")
        
        # MAPE
        if metrics['MAPE'] != float('inf'):
            if metrics['MAPE'] <= 10:
                interpretation.append(f"MAPE: {metrics['MAPE']:.1f}% - Excellente précision")
            elif metrics['MAPE'] <= 20:
                interpretation.append(f"MAPE: {metrics['MAPE']:.1f}% - Bonne précision")
            else:
                interpretation.append(f"MAPE: {metrics['MAPE']:.1f}% - Précision à améliorer")
        
        # Tracking Signal
        if metrics['Tracking_Signal'] != float('inf'):
            if metrics['Tracking_Signal'] <= 4:
                interpretation.append(f"Tracking Signal: {metrics['Tracking_Signal']:.1f} - Pas de biais détecté")
            else:
                interpretation.append(f"Tracking Signal: {metrics['Tracking_Signal']:.1f} - Biais possible")
        
        return interpretation