"""
Sélecteur de modèles - Choix du meilleur modèle basé sur les métriques
"""

import pandas as pd
from evaluation_metrics import EvaluationMetrics

class ModelSelector:
    def __init__(self):
        self.evaluator = EvaluationMetrics()
        self.selection_criteria = {
            'primary': 'Composite_Score',  # Critère principal
            'secondary': 'MAPE',           # Critère secondaire
            'quality_threshold': 0.3       # Score minimum acceptable
        }
    
    def select_best_model(self, scores):
        """Sélectionne le meilleur modèle basé sur les scores"""
        if not scores:
            return None
            
        # Classement des modèles
        ranking = self.evaluator.rank_models(scores)
        
        # Sélection du meilleur modèle
        best_model = self._find_best_model(ranking, scores)
        
        # Analyse de confiance
        confidence = self._calculate_confidence(ranking)
        
        return {
            'name': best_model['Model'],
            'score': best_model['Score'],
            'quality': best_model['Quality'],
            'metrics': scores[best_model['Model']],
            'confidence': confidence,
            'ranking': ranking,
            'recommendation': self._generate_recommendation(best_model, confidence)
        }
    
    def _find_best_model(self, ranking, scores):
        """Trouve le meilleur modèle selon les critères"""
        if not ranking:
            return None
            
        # Premier choix : meilleur score composite
        top_model = ranking[0]
        
        # Vérification de la qualité minimale
        if top_model['Score'] < self.selection_criteria['quality_threshold']:
            # Recherche d'un modèle alternatif acceptable
            for model in ranking:
                if model['Score'] >= self.selection_criteria['quality_threshold']:
                    return model
        
        return top_model
    
    def _calculate_confidence(self, ranking):
        """Calcule le niveau de confiance dans la sélection"""
        if len(ranking) < 2:
            return "Faible"
            
        best_score = ranking[0]['Score']
        second_best_score = ranking[1]['Score']
        
        # Différence entre le meilleur et le second
        score_gap = best_score - second_best_score
        
        if score_gap > 0.2:
            return "Élevée"
        elif score_gap > 0.1:
            return "Moyenne"
        else:
            return "Faible"
    
    def _generate_recommendation(self, best_model, confidence):
        """Génère une recommandation basée sur l'analyse"""
        recommendations = []
        
        # Recommandation principale
        recommendations.append(f"Modèle recommandé: {best_model['Model']}")
        recommendations.append(f"Qualité: {best_model['Quality']}")
        recommendations.append(f"Confiance: {confidence}")
        
        # Recommandations spécifiques selon le modèle
        model_name = best_model['Model']
        
        if model_name == "Prophet":
            recommendations.append("✅ Excellent pour données avec saisonnalité forte")
            recommendations.append("✅ Gère automatiquement les tendances et événements")
        elif model_name == "Random_Forest":
            recommendations.append("✅ Bon pour patterns complexes et non-linéaires")
            recommendations.append("⚠️ Nécessite plus de données historiques")
        elif model_name == "ARIMA":
            recommendations.append("✅ Modèle statistique robuste")
            recommendations.append("⚠️ Sensible aux données aberrantes")
        elif model_name == "Exponential_Smoothing":
            recommendations.append("✅ Bon équilibre simplicité/performance")
            recommendations.append("✅ Adapté aux séries avec tendance")
        elif model_name == "Linear_Regression":
            recommendations.append("✅ Modèle simple et interprétable")
            recommendations.append("⚠️ Assume une relation linéaire")
        else:  # Moving Average
            recommendations.append("✅ Modèle simple et stable")
            recommendations.append("⚠️ Ne capture pas les tendances complexes")
        
        # Recommandations selon la confiance
        if confidence == "Faible":
            recommendations.append("🔍 Considérer plusieurs modèles pour validation croisée")
            recommendations.append("📊 Collecter plus de données si possible")
        
        return recommendations
    
    def compare_top_models(self, scores, top_n=3):
        """Compare les N meilleurs modèles"""
        ranking = self.evaluator.rank_models(scores)
        top_models = ranking[:min(top_n, len(ranking))]
        
        comparison = {
            'models': top_models,
            'analysis': self._analyze_top_models(top_models, scores)
        }
        
        return comparison
    
    def _analyze_top_models(self, top_models, scores):
        """Analyse comparative des top modèles"""
        analysis = []
        
        if len(top_models) >= 2:
            best = top_models[0]
            second = top_models[1]
            
            score_diff = (best['Score'] - second['Score']) * 100
            analysis.append(f"Différence de performance: {score_diff:.1f}%")
            
            # Analyse des forces/faiblesses
            best_metrics = scores[best['Model']]
            second_metrics = scores[second['Model']]
            
            if best_metrics['MAPE'] < second_metrics['MAPE']:
                analysis.append(f"{best['Model']} plus précis en pourcentage")
            
            if best_metrics['Tracking_Signal'] < second_metrics['Tracking_Signal']:
                analysis.append(f"{best['Model']} moins de biais systématique")
        
        return analysis
    
    def get_model_insights(self, model_name, metrics):
        """Fournit des insights spécifiques sur un modèle"""
        insights = []
        
        # Analyse des métriques
        if metrics['MAPE'] != float('inf'):
            if metrics['MAPE'] <= 5:
                insights.append("🎯 Très haute précision")
            elif metrics['MAPE'] <= 15:
                insights.append("✅ Précision satisfaisante")
            else:
                insights.append("⚠️ Précision à améliorer")
        
        if metrics['Tracking_Signal'] <= 2:
            insights.append("✅ Très faible biais")
        elif metrics['Tracking_Signal'] <= 4:
            insights.append("✅ Biais acceptable")
        else:
            insights.append("⚠️ Biais détecté - vérifier le modèle")
        
        return insights
    
    def validate_selection(self, best_model, scores):
        """Valide la sélection du modèle"""
        validation = {
            'valid': True,
            'warnings': [],
            'recommendations': []
        }
        
        metrics = best_model['metrics']
        
        # Vérifications de qualité
        if metrics['MAPE'] > 50:
            validation['warnings'].append("MAPE très élevé - fiabilité questionnable")
            validation['recommendations'].append("Vérifier la qualité des données")
        
        if metrics['Tracking_Signal'] > 8:
            validation['warnings'].append("Tracking Signal élevé - biais important")
            validation['recommendations'].append("Revoir la période d'entraînement")
        
        if best_model['confidence'] == "Faible":
            validation['warnings'].append("Confiance faible dans la sélection")
            validation['recommendations'].append("Tester plusieurs modèles en parallèle")
        
        # Si trop d'avertissements
        if len(validation['warnings']) >= 3:
            validation['valid'] = False
            validation['recommendations'].append("Collecter plus de données ou revoir la stratégie")
        
        return validation