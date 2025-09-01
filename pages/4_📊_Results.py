"""
📊 Résultats et Dashboard - Page 4
Dashboard professionnel avec métriques, classements et comparaisons
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import sys
import os

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import (
    load_css, render_header, render_alert, render_progress_workflow, 
    render_metric_card, render_status_badge
)

try:
    from forecast_models import ForecastModels
    from evaluation_metrics import EvaluationMetrics  
    from model_selector import ModelSelector
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False

# Configuration de la page
st.set_page_config(
    page_title="Results Dashboard - AI Sales Forecast",
    page_icon="📊",
    layout="wide"
)

# Chargement du CSS
load_css()

def generate_forecasts_and_evaluation():
    """Génère les prévisions et évaluations pour tous les modèles sélectionnés"""
    
    if not MODELS_AVAILABLE:
        return None, "Modules de prévision non disponibles"
    
    try:
        # Récupérer les données et paramètres
        analysis_result = st.session_state['analysis_result']
        
        # Anti-cache géré en amont dans main()
        selected_models = st.session_state.get('selected_models', [])
        forecast_horizon = st.session_state.get('forecast_horizon', 6)
        validation_months = st.session_state.get('validation_months', 6)
        
        df = analysis_result['cleaned_data']
        
        if len(df) < validation_months + 6:
            return None, f"Données insuffisantes. Minimum {validation_months + 6} mois requis."
        
        # Séparation train/test
        split_idx = len(df) - validation_months
        train_data = df[:split_idx].copy()
        test_data = df[split_idx:].copy()
        
        # Initialisation des modules
        forecaster = ForecastModels()
        evaluator = EvaluationMetrics()
        
        # Génération des prévisions
        test_forecasts = forecaster.generate_all_forecasts(train_data, len(test_data))
        future_forecasts = forecaster.generate_all_forecasts(df, forecast_horizon)
        
        # NOUVEAU: Calcul intervalles de confiance (conditionnel)
        confidence_intervals = {}
        advanced_options = st.session_state.get('advanced_options', {})
        if advanced_options.get('show_confidence_intervals', False):
            print("Calcul des intervalles de confiance activé...")
            confidence_intervals = forecaster.calculate_confidence_intervals(
                train_data, test_data, confidence_level=0.95
            )
            print(f"Intervalles calculés pour {len(confidence_intervals)} modèles")
        
        # Filtrer selon les modèles sélectionnés
        model_mapping = {
            "Random Forest": "Random_Forest",
            "XGBoost": "XGBoost", 
            "Prophet": "Prophet",
            "ARIMA": "ARIMA",
            "Exponential Smoothing": "Exponential_Smoothing",
            "Linear Regression": "Linear_Regression",
            "Moving Average": "Moving_Average"
        }
        
        selected_model_keys = [model_mapping.get(model, model) for model in selected_models if model_mapping.get(model) in test_forecasts]
        
        test_forecasts = {k: v for k, v in test_forecasts.items() if k in selected_model_keys}
        future_forecasts = {k: v for k, v in future_forecasts.items() if k in selected_model_keys}
        
        # Évaluation des performances
        results_eval = evaluator.evaluate_all_models(test_forecasts, test_data)
        
        # Sélection du champion
        selector = ModelSelector()
        best_model_info = selector.select_best_model(results_eval)
        champion_model = best_model_info['name'] if best_model_info else list(future_forecasts.keys())[0]
        
        # CORRECTION CRITIQUE: Calcul champion unifié basé sur validation réelle
        # Au lieu de deux systèmes de sélection différents
        if test_forecasts and len(test_data) > 0:
            # Sélectionner le champion avec le meilleur Score Composite ET des prévisions valides
            valid_models = {k: v for k, v in test_forecasts.items() 
                           if v.get('status') == 'success' and len(v.get('forecast', [])) >= len(test_data)}
            
            if valid_models:
                unified_champion = max(valid_models.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
                unified_champion_metrics = results_eval[unified_champion]
            else:
                # Fallback: meilleur Score Composite global
                unified_champion = max(results_eval.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
                unified_champion_metrics = results_eval.get(unified_champion, {})
        else:
            # Fallback: meilleur Score Composite global si pas de test_forecasts
            unified_champion = max(results_eval.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
            unified_champion_metrics = results_eval.get(unified_champion, {})

        return {
            'test_forecasts': test_forecasts,
            'future_forecasts': future_forecasts,
            'results_eval': results_eval,
            'champion_model': unified_champion,  # ← Champion unifié
            'champion_metrics': unified_champion_metrics,
            'best_model_info': best_model_info,
            'train_data': train_data,
            'test_data': test_data,
            'confidence_intervals': confidence_intervals  # ← NOUVEAU: Intervalles de confiance
        }, None
        
    except Exception as e:
        return None, f"Erreur génération prévisions: {str(e)}"

def create_performance_charts(results_eval, test_data, test_forecasts, confidence_intervals=None):
    """Crée les graphiques de performance"""
    
    # Initialisation des variables de retour
    fig_validation = None
    debug_info = ""
    
    # Graphique comparaison des modèles
    model_names = []
    mape_values = []
    colors = []
    
    # Utiliser la logique robuste de sélection champion (comme dans generate_forecasts_and_evaluation)
    valid_models = {k: v for k, v in test_forecasts.items() 
                   if v.get('status') == 'success' and len(v.get('forecast', [])) >= len(test_data)}
    
    if valid_models:
        champion_model = max(valid_models.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
    else:
        champion_model = max(results_eval.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
    
    
    # Trier par Score Composite (meilleur en premier)
    sorted_results = sorted(results_eval.items(), key=lambda x: x[1].get('Composite_Score', 0), reverse=True)
    
    for model, metrics in sorted_results:
        model_display = model.replace('_', ' ')
        model_names.append(model_display)
        mape_values.append(metrics.get('MAPE', 0))
        
        # Couleur spéciale pour le champion - PRIORITÉ ABSOLUE
        if model == champion_model:
            colors.append('#FFD700')  # Or pour champion 👑
        else:
            # Couleur selon performance MAPE pour les autres
            mape = metrics.get('MAPE', 0)
            if mape <= 10:
                colors.append('#10B981')  # Vert excellent
            elif mape <= 20:
                colors.append('#F59E0B')  # Orange bon  
            else:
                colors.append('#EF4444')  # Rouge acceptable
    
    fig_performance = go.Figure(data=[
        go.Bar(
            x=mape_values,
            y=model_names,
            orientation='h',
            marker=dict(color=colors),
            text=[f"{val:.1f}%" for val in mape_values],
            textposition='auto'
        )
    ])
    
    fig_performance.update_layout(
        title='🎯 Performance des Modèles (MAPE %)',
        xaxis_title='MAPE (%)',
        yaxis_title='Modèles'
    )
    
    fig_performance.update_layout(
        height=400,
        showlegend=False,
        coloraxis_showscale=False
    )
    
    # Graphique prévisions vs réalité pour le champion
    # Debug: vérifier les données disponibles
    # Diagnostic détaillé de tous les modèles
    debug_details = []
    if test_forecasts:
        for model_name, forecasts in test_forecasts.items():
            forecast_len = len(forecasts) if forecasts else 0
            debug_details.append(f"    - {model_name}: {forecast_len} prévisions")
    
    debug_info += f"""
    **Debug Graphique Validation:**
    - test_forecasts disponible: {bool(test_forecasts)}
    - test_data length: {len(test_data) if test_data is not None else 0}
    - Keys dans test_forecasts: {list(test_forecasts.keys()) if test_forecasts else 'None'}
    
    **Detail par modele:**
{chr(10).join(debug_details)}
    """
    
    # UTILISER LE CHAMPION UNIFIÉ (sélectionné par Score Composite maximal)
    champion_key = max(results_eval.keys(), key=lambda k: results_eval[k].get('Composite_Score', 0))
    if test_forecasts and len(test_data) > 0:
        champion_data = test_forecasts.get(champion_key, {})
        if champion_data.get('status') == 'success':
            champion_forecasts = champion_data.get('forecast', [])
        else:
            champion_forecasts = []
        
        debug_info += f"""
    - Champion unifié: {champion_key}
    - Champion forecasts length: {len(champion_forecasts) if champion_forecasts else 0}
    - Test data length needed: {len(test_data)}
    """
        
        # Ajuster test_data à la longueur des prévisions disponibles
        if champion_forecasts:
            available_forecasts = len(champion_forecasts)
            test_data_adjusted = test_data.tail(available_forecasts).copy()
            debug_info += f"\n    - Test data ajusté: {len(test_data_adjusted)} mois (au lieu de {len(test_data)})"
        else:
            test_data_adjusted = test_data
        
        # Création du graphique de validation si données disponibles
        if champion_forecasts and len(champion_forecasts) > 0:
            fig_validation = go.Figure()
            
            # Valeurs réelles (ajustées)
            fig_validation.add_trace(go.Scatter(
                x=test_data_adjusted['Date'],
                y=test_data_adjusted['Ventes'],
                mode='lines+markers',
                name='Valeurs Réelles',
                line=dict(color='#1F2937', width=3),
                marker=dict(size=8)
            ))
            
            # Prévisions CHAMPION (couleur OR unifiée)
            fig_validation.add_trace(go.Scatter(
                x=test_data_adjusted['Date'],
                y=champion_forecasts[:len(test_data_adjusted)],
                mode='lines+markers', 
                name=f'👑 Prévisions {champion_key.replace("_", " ")}',
                line=dict(color='#FFD700', width=3, dash='dash'),  # OR pour champion
                marker=dict(size=8, color='#FFD700')  # Marqueurs OR aussi
            ))
            
            # NOUVEAU: Intervalles de confiance (conditionnel)
            if confidence_intervals and champion_key in confidence_intervals:
                confidence_data = confidence_intervals[champion_key]
                
                if confidence_data and 'lower_bound' in confidence_data and 'upper_bound' in confidence_data:
                    # Ajuster aux données de test
                    lower_bounds = confidence_data['lower_bound'][:len(test_data_adjusted)]
                    upper_bounds = confidence_data['upper_bound'][:len(test_data_adjusted)]
                    dates = test_data_adjusted['Date']
                    
                    # Bande supérieure
                    fig_validation.add_trace(go.Scatter(
                        x=dates,
                        y=upper_bounds,
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False,
                        hovertemplate='Limite sup: %{y:.0f}<extra></extra>'
                    ))
                    
                    # Bande inférieure avec remplissage
                    fig_validation.add_trace(go.Scatter(
                        x=dates,
                        y=lower_bounds,
                        fill='tonexty',  # Remplir jusqu'à la trace précédente
                        mode='lines',
                        line=dict(width=0),
                        name=f'Intervalle 95% confiance',
                        fillcolor='rgba(51, 148, 154, 0.2)',
                        hovertemplate='Limite inf: %{y:.0f}<extra></extra>'
                    ))
                    
                    debug_info += f"\n    - Intervalles confiance ajoutés pour {champion_key}"
            
            fig_validation.update_layout(
                title='📈 Validation: Prévisions vs Réalité (Champion)',
                xaxis_title='Date',
                yaxis_title='Ventes (unités)',
                height=400,
                hovermode='x unified'
            )
        else:
            fig_validation = None
    else:
        # Pas de données de test disponibles
        debug_info += "\n    - ERREUR: Pas de données test_forecasts disponibles"
        fig_validation = None
    
    return fig_performance, fig_validation, debug_info

def main():
    """Page principale des résultats"""
    
    # Vérifier prérequis
    if 'selected_models' not in st.session_state:
        render_header()
        render_alert(
            "⚠️ Veuillez d'abord configurer les modèles.", 
            "warning"
        )
        
        if st.button("⬅️ Retour Configuration", type="primary"):
            st.switch_page("pages/3_⚙️_Model_Config.py")
        return
    
    # Header
    render_header()
    
    # Espacement visuel
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Progress workflow
    render_progress_workflow(4, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # VÉRIFICATION ANTI-CACHE PRÉLIMINAIRE
    if 'analysis_result' in st.session_state:
        analysis_result = st.session_state['analysis_result']
        current_data_signature = f"{len(analysis_result['cleaned_data'])}_{analysis_result['cleaned_data']['Ventes'].sum():.0f}_{analysis_result['cleaned_data']['Ventes'].std():.2f}"
        stored_signature = st.session_state.get('data_signature', '')
        
        # Si nouvelles données détectées, forcer la régénération
        if current_data_signature != stored_signature:
            if 'forecast_results' in st.session_state:
                del st.session_state['forecast_results']
            st.session_state['data_signature'] = current_data_signature
            st.info("🔄 Nouvelles données détectées - L'IA s'adapte automatiquement à vos nouvelles données...")
    
    # Générer les prévisions si pas encore fait OU si invalidées par anti-cache
    if 'forecast_results' not in st.session_state:
        st.markdown("""
            <div class="fade-in">
                <h2>🔄 Génération des Prévisions en Cours...</h2>
                <p style="color: #6B7280;">
                    Entraînement des modèles IA et calcul des métriques de performance.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        with st.spinner("🤖 Entraînement des modèles en cours..."):
            results, error = generate_forecasts_and_evaluation()
        
        if error:
            render_alert(f"❌ {error}", "error")
            return
        
        st.session_state['forecast_results'] = results
        st.rerun()
    
    results = st.session_state['forecast_results']
    
    # Titre de la section avec contrôles
    col_title, col_controls = st.columns([3, 1])
    
    with col_title:
        st.markdown("""
            <div class="fade-in">
                <h2>📊 Dashboard des Résultats</h2>
                <p style="color: #6B7280; margin-bottom: 2rem;">
                    Analyse complète des performances et sélection automatique du champion.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col_controls:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Recalculer", help="Force le recalcul de tous les modèles", type="secondary"):
            # Supprimer les résultats cachés pour forcer recalcul
            if 'forecast_results' in st.session_state:
                del st.session_state['forecast_results']
            st.success("♻️ Recalcul forcé - Actualisation en cours...")
            st.rerun()
    
    # Métriques du champion
    champion_model = results['champion_model']
    champion_metrics = results.get('champion_metrics', results['results_eval'].get(champion_model, {}))
    champion_display = champion_model.replace('_', ' ')
    
    # Section Champion
    st.markdown(f"""
        <div class="metric-card fade-in" style="background: linear-gradient(135deg, #33949A 0%, #2a7c82 100%); color: white; text-align: center; padding: 2rem;">
            <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">👑 MODÈLE CHAMPION</div>
            <div style="font-size: 2rem; font-weight: 700; margin-bottom: 1rem;">{champion_display}</div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1rem;">
                <div>
                    <div style="font-size: 1.5rem; font-weight: 600;">{champion_metrics.get('MAPE', 0):.1f}%</div>
                    <div style="font-size: 0.9rem; opacity: 0.9;">MAPE</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: 600;">{champion_metrics.get('Tracking_Signal', 0):+.2f}</div>
                    <div style="font-size: 0.9rem; opacity: 0.9;">Tracking Signal</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: 600;">{champion_metrics.get('Composite_Score', 0):.3f}</div>
                    <div style="font-size: 0.9rem; opacity: 0.9;">Score Composite</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Métriques détaillées
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        mape = champion_metrics.get('MAPE', 0)
        mape_status = "excellent" if mape <= 10 else "good" if mape <= 20 else "acceptable"
        render_metric_card(
            "🎯 Précision (MAPE)",
            f"{mape:.1f}%",
            color="success" if mape <= 10 else "warning" if mape <= 20 else "error"
        )
    
    with col2:
        mad = champion_metrics.get('MAD', 0)
        render_metric_card(
            "📏 Erreur Absolue Moyenne",
            f"{mad:,.0f}",
            color="primary"
        )
    
    with col3:
        ts = champion_metrics.get('Tracking_Signal', 0)
        ts_status = "excellent" if abs(ts) <= 2 else "good" if abs(ts) <= 4 else "acceptable"
        render_metric_card(
            "📊 Tracking Signal",
            f"{ts:+.2f}",
            color="success" if abs(ts) <= 2 else "warning" if abs(ts) <= 4 else "error"
        )
    
    with col4:
        rmse = champion_metrics.get('RMSE', 0)
        render_metric_card(
            "📈 RMSE",
            f"{rmse:,.0f}",
            color="secondary"
        )
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Graphiques de performance
    fig_performance, fig_validation, debug_info = create_performance_charts(
        results['results_eval'], 
        results['test_data'],
        results['test_forecasts'],
        results.get('confidence_intervals', {})  # ← NOUVEAU: Passer intervalles de confiance
    )
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.plotly_chart(fig_performance, use_container_width=True)
    
    with col_chart2:
        if fig_validation:
            st.plotly_chart(fig_validation, use_container_width=True)
        else:
            st.info("📊 Graphique de validation non disponible")
            with st.expander("🔍 Diagnostic Technique"):
                st.markdown(debug_info)
    
    # Tableau de classement détaillé
    st.markdown("### 🏆 Classement Détaillé des Modèles")
    
    # Préparer les données pour le tableau
    ranking_data = []
    for i, (model, metrics) in enumerate(sorted(results['results_eval'].items(), 
                                               key=lambda x: x[1].get('Composite_Score', 0), 
                                               reverse=True), 1):
        
        model_display = model.replace('_', ' ')
        mape = metrics.get('MAPE', 0)
        mad = metrics.get('MAD', 0)
        ts = metrics.get('Tracking_Signal', 0)
        score = metrics.get('Composite_Score', 0)
        
        # Status
        if model == champion_model:
            status = "👑 Champion"
        elif score > 0:
            status = "✅ Valide"
        else:
            status = "❌ Éliminé"
        
        # Qualité
        if mape <= 10 and abs(ts) <= 2:
            quality = "🟢 Excellent"
        elif mape <= 20 and abs(ts) <= 4:
            quality = "🟡 Bon"
        else:
            quality = "🟨 Acceptable"
        
        ranking_data.append({
            "Rang": i,
            "Modèle": model_display,
            "Status": status,
            "MAPE (%)": f"{mape:.1f}",
            "MAD": f"{mad:,.0f}",
            "RMSE": f"{metrics.get('RMSE', 0):,.0f}",
            "Tracking Signal": f"{ts:+.2f}",
            "Score Composite": f"{score:.3f}",
            "Qualité": quality
        })
    
    ranking_df = pd.DataFrame(ranking_data)
    
    st.dataframe(
        ranking_df,
        use_container_width=True,
        height=300,
        hide_index=True
    )
    
    # Interprétation des résultats
    st.markdown("### 📋 Interprétation des Résultats")
    
    col_interp1, col_interp2 = st.columns(2)
    
    with col_interp1:
        st.markdown(f"""
        **🏆 Champion Sélectionné: {champion_display}**
        
        **Pourquoi ce modèle ?**
        - Score composite le plus élevé: {champion_metrics.get('Composite_Score', 0):.3f}
        - MAPE de {champion_metrics.get('MAPE', 0):.1f}% ({"excellent" if champion_metrics.get('MAPE', 0) <= 10 else "bon" if champion_metrics.get('MAPE', 0) <= 20 else "acceptable"})
        - Tracking Signal: {champion_metrics.get('Tracking_Signal', 0):+.2f} ({"excellent" if abs(champion_metrics.get('Tracking_Signal', 0)) <= 2 else "bon" if abs(champion_metrics.get('Tracking_Signal', 0)) <= 4 else "acceptable"})
        """)
    
    with col_interp2:
        st.markdown("""
        **📊 Légende des Métriques:**
        - **MAPE**: Erreur moyenne en % (plus bas = mieux)
        - **MAD**: Erreur absolue moyenne en unités
        - **RMSE**: Erreur quadratique moyenne (pénalise gros écarts)
        - **Tracking Signal**: Détection de biais (idéal: -2 à +2)
        - **Score Composite**: Évaluation globale (0 à 1)
        
        **📊 Calcul du Score Composite:**
        - 40% MAPE (précision) + 30% MAD (stabilité) + 20% Tracking Signal (biais) + 10% RMSE
        - Plus le score est proche de 1, meilleure est la performance globale
        
        **🎯 Critères de Qualité:**
        - 🟢 **Excellent**: MAPE ≤ 10% et |TS| ≤ 2
        - 🟡 **Bon**: MAPE ≤ 20% et |TS| ≤ 4  
        - 🟨 **Acceptable**: MAPE ≤ 30% et |TS| ≤ 8
        """)
    
    # NOUVEAU: Diagnostics détaillés (conditionnel)
    advanced_options = st.session_state.get('advanced_options', {})
    if advanced_options.get('detailed_diagnostics', False):
        st.markdown("---")
        st.markdown("### 🔬 Diagnostics Avancés")
        
        # Note explicative sur la différence de scoring
        st.info("""
        📋 **Note Importante** : Les scores ci-dessous analysent la **qualité statistique des résidus** 
        et peuvent différer du classement principal qui évalue la **précision des prévisions** (Score Composite).
        
        - **Classement Principal** → Précision (MAPE, MAD, RMSE, Tracking Signal)
        - **Diagnostics Avancés** → Qualité statistique (normalité, autocorrélation, outliers)
        """)
        
        # Import conditionnel du module diagnostics
        try:
            import sys
            import os
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
            from advanced_diagnostics import AdvancedDiagnostics
            
            # Onglets pour différents modèles
            model_tabs = st.tabs([model.replace('_', ' ') for model in results['results_eval'].keys() if results['results_eval'][model].get('MAPE', float('inf')) != float('inf')])
            
            valid_models = [model for model in results['results_eval'].keys() if results['results_eval'][model].get('MAPE', float('inf')) != float('inf')]
            
            for tab, model_name in zip(model_tabs, valid_models):
                with tab:
                    st.markdown(f"#### Analyse pour {model_name.replace('_', ' ')}")
                    
                    # Récupérer données pour diagnostics
                    if model_name in results['test_forecasts'] and results['test_forecasts'][model_name].get('status') == 'success':
                        forecasts = results['test_forecasts'][model_name]['forecast']
                        actual_values = results['test_data']['Ventes'].values[:len(forecasts)]
                        
                        if len(actual_values) > 0 and len(forecasts) > 0:
                            # Analyse des résidus
                            analysis = AdvancedDiagnostics.analyze_residuals(
                                actual_values, forecasts, model_name.replace('_', ' ')
                            )
                            
                            # Métriques qualité
                            quality_metrics = AdvancedDiagnostics.calculate_model_quality_metrics(analysis)
                            
                            # Colonnes pour affichage
                            col_diag1, col_diag2 = st.columns([2, 1])
                            
                            with col_diag1:
                                # Graphiques de diagnostic
                                fig_diagnostics = AdvancedDiagnostics.create_residuals_plots(analysis)
                                st.plotly_chart(fig_diagnostics, use_container_width=True)
                            
                            with col_diag2:
                                # Rapport textuel
                                report = AdvancedDiagnostics.generate_diagnostic_report(analysis, quality_metrics)
                                st.markdown(report)
                                
                                # Métriques en boîtes
                                st.metric("Score Qualité", f"{quality_metrics['quality_score']:.0f}/100")
                                st.metric("Outliers", f"{quality_metrics['outliers_count']}")
                                st.metric("Asymétrie", f"{quality_metrics['skewness']:.3f}")
                        else:
                            st.warning("Données insuffisantes pour les diagnostics")
                    else:
                        st.error(f"Modèle {model_name} non disponible pour diagnostics")
                        
        except ImportError as e:
            st.error(f"Module diagnostics non disponible: {e}")
        except Exception as e:
            st.error(f"Erreur diagnostics: {e}")
    
    # Boutons de navigation
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("⬅️ Retour Configuration", use_container_width=True):
            st.switch_page("pages/3_⚙️_Model_Config.py")
    
    with col_btn3:
        if st.button("➡️ Voir Prévisions", type="primary", use_container_width=True):
            st.switch_page("pages/5_📈_Forecasts.py")

def render_sidebar():
    """Sidebar avec résumé résultats"""
    with st.sidebar:
        st.markdown("### 📊 Résultats")
        
        if 'forecast_results' in st.session_state:
            results = st.session_state['forecast_results']
            champion = results['champion_model'].replace('_', ' ')
            champion_metrics = results['results_eval'][results['champion_model']]
            
            st.success("🎯 Analyse IA terminée - Champion identifié avec succès !")
            
            # Champion
            st.markdown(f"**👑 Champion:**")
            st.info(f"{champion}")
            
            # Métriques clés
            mape = champion_metrics.get('MAPE', 0)
            ts = champion_metrics.get('Tracking_Signal', 0)
            score = champion_metrics.get('Composite_Score', 0)
            
            st.markdown("**📊 Performance:**")
            st.metric("MAPE", f"{mape:.1f}%")
            st.metric("Tracking Signal", f"{ts:+.2f}")
            st.metric("Score", f"{score:.3f}")
            
            # Nombre de modèles
            total_models = len(results['results_eval'])
            st.markdown(f"**🤖 {total_models} modèles** évalués")
        
        else:
            st.info("🤖 Intelligence Artificielle en action - Analyse de vos données en cours...")
        
        st.markdown("---")
        
        # Guide métriques
        st.markdown("### 📚 Guide Métriques")
        st.markdown("""
        **MAPE (Mean Absolute Percentage Error):**
        - < 10%: Excellent
        - 10-20%: Bon  
        - > 20%: À améliorer
        
        **Tracking Signal:**
        - -2 à +2: Excellent
        - -4 à +4: Acceptable
        - |TS| > 4: Biais détecté
        """)

if __name__ == "__main__":
    render_sidebar()
    main()