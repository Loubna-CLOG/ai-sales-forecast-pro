"""
⚙️ Configuration des Modèles - Page 3
Paramétrage des modèles IA et options avancées
"""

import streamlit as st
import pandas as pd
import sys
import os

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import (
    load_css, render_header, render_alert, render_progress_workflow, 
    render_metric_card
)

# Configuration de la page
st.set_page_config(
    page_title="Model Config - AI Sales Forecast",
    page_icon="⚙️",
    layout="wide"
)

# Chargement du CSS
load_css()

def main():
    """Page principale de configuration"""
    
    # Vérifier si l'analyse a été faite
    if 'analysis_result' not in st.session_state:
        render_header()
        render_alert(
            "⚠️ Veuillez d'abord effectuer l'analyse des données.", 
            "warning"
        )
        
        if st.button("⬅️ Retour à l'Analyse", type="primary"):
            st.switch_page("pages/2_🔍_Data_Analysis.py")
        return
    
    # Header
    render_header()
    
    # Progress workflow
    render_progress_workflow(3, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Titre de la section
    st.markdown("""
        <div class="fade-in">
            <h2>⚙️ Configuration des Modèles IA</h2>
            <p style="color: #6B7280; margin-bottom: 2rem;">
                Sélectionnez les modèles à utiliser et configurez les paramètres de prévision.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Configuration en colonnes
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Sélection des modèles
        st.markdown("### 🤖 Sélection des Modèles")
        
        # Informations sur les données pour recommandations
        analysis_result = st.session_state['analysis_result']
        # Utiliser les données nettoyées pour le calcul du split train/test
        cleaned_data = analysis_result['cleaned_data']
        data_count = len(cleaned_data)  # 36 mois au lieu de 33
        
        models_config = {
            "Random Forest": {
                "description": "🌳 Ensemble learning, excellent pour données non-linéaires",
                "recommended": True,
                "complexity": "Moyenne",
                "best_for": "Données complexes avec saisonnalité"
            },
            "XGBoost": {
                "description": "🚀 Gradient boosting avancé, très haute performance",
                "recommended": data_count >= 24,
                "complexity": "Élevée", 
                "best_for": "Données volumineuses, patterns complexes"
            },
            "Prophet": {
                "description": "📈 Modèle Facebook, excellent pour saisonnalité forte",
                "recommended": data_count >= 18,
                "complexity": "Moyenne",
                "best_for": "Données avec tendances et saisonnalité"
            },
            "ARIMA": {
                "description": "📊 Modèle statistique classique, robuste",
                "recommended": True,
                "complexity": "Moyenne",
                "best_for": "Séries temporelles stationnaires"
            },
            "Exponential Smoothing": {
                "description": "📉 Lissage exponentiel, simple et efficace",
                "recommended": True,
                "complexity": "Faible",
                "best_for": "Données avec tendance légère"
            },
            "Linear Regression": {
                "description": "📏 Régression linéaire, base de référence",
                "recommended": True,
                "complexity": "Faible", 
                "best_for": "Tendances linéaires simples"
            },
            "Moving Average": {
                "description": "📱 Moyennes mobiles, très simple",
                "recommended": data_count < 18,
                "complexity": "Très faible",
                "best_for": "Prévisions à court terme"
            }
        }
        
        # Interface de sélection des modèles
        selected_models = []
        
        for model_name, config in models_config.items():
            col_check, col_info = st.columns([1, 4])
            
            with col_check:
                # Checkbox avec recommandation par défaut
                default_selected = config["recommended"]
                is_selected = st.checkbox(
                    "",
                    value=default_selected,
                    key=f"model_{model_name.replace(' ', '_')}"
                )
                
                if is_selected:
                    selected_models.append(model_name)
            
            with col_info:
                # Informations sur le modèle
                rec_badge = "🌟 **Recommandé**" if config["recommended"] else "⚪ Optionnel"
                complexity_color = {
                    "Très faible": "#10B981",
                    "Faible": "#10B981", 
                    "Moyenne": "#F59E0B",
                    "Élevée": "#EF4444"
                }
                
                st.markdown(f"""
                    <div style="padding: 0.75rem; border: 1px solid #E5E7EB; border-radius: 6px; margin-bottom: 0.5rem;">
                        <div style="display: flex; justify-content: between; align-items: center; margin-bottom: 0.5rem;">
                            <strong style="color: #1F2937;">{model_name}</strong>
                            <span style="font-size: 0.8rem; color: {complexity_color.get(config['complexity'], '#6B7280')};">
                                Complexité: {config['complexity']}
                            </span>
                        </div>
                        <p style="margin: 0.5rem 0; color: #6B7280; font-size: 0.9rem;">
                            {config['description']}
                        </p>
                        <div style="font-size: 0.8rem;">
                            <span style="color: #33949A;">💡 Idéal pour:</span> 
                            <span style="color: #6B7280;">{config['best_for']}</span>
                            <br>
                            {rec_badge}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        
        # Sauvegarder la sélection
        st.session_state['selected_models'] = selected_models
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Paramètres de prévision
        st.markdown("### 📅 Paramètres de Prévision")
        
        param_col1, param_col2 = st.columns(2)
        
        with param_col1:
            forecast_horizon = st.slider(
                "🔮 Horizon de prévision (mois)",
                min_value=3,
                max_value=18, 
                value=6,
                help="Nombre de mois à prévoir dans le futur"
            )
        
        with param_col2:
            validation_months = st.slider(
                "✅ Mois de validation",
                min_value=3,
                max_value=min(12, data_count // 2),
                value=min(6, data_count // 4),
                help="Nombre de mois récents utilisés pour tester les modèles"
            )
        
        st.session_state['forecast_horizon'] = forecast_horizon
        st.session_state['validation_months'] = validation_months
        
        # Informations sur la séparation des données
        total_months = data_count
        train_months = total_months - validation_months
        
        st.info(f"""
        📊 **Répartition des données:** 
        - 🎓 Entraînement: {train_months} mois  
        - ✅ Validation: {validation_months} mois  
        - 🔮 Prévisions: {forecast_horizon} mois futurs
        """)
    
    with col2:
        # Résumé de configuration
        st.markdown("""
            <div class="metric-card fade-in">
                <h3 style="color: #33949A; margin-bottom: 1rem;">📋 Résumé Configuration</h3>
            </div>
        """, unsafe_allow_html=True)
        
        # Nombre de modèles sélectionnés
        if selected_models:
            st.metric("🤖 Modèles sélectionnés", len(selected_models))
            
            st.markdown("**Modèles actifs:**")
            for model in selected_models:
                st.markdown(f"✅ {model}")
        else:
            st.warning("⚠️ Sélectionnez au moins un modèle")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Recommandations basées sur les données
        st.markdown("### 💡 Recommandations")
        
        recommendations = []
        
        if data_count < 18:
            recommendations.append("📅 Données limitées: privilégiez Moving Average et Linear Regression")
        elif data_count >= 36:
            recommendations.append("📈 Données riches: XGBoost et Prophet recommandés")
        
        cv = analysis_result['stats']['cv']
        if cv > 0.4:
            recommendations.append("📊 Forte variabilité: Random Forest et XGBoost conseillés")
        elif cv < 0.2:
            recommendations.append("📏 Données stables: Linear Regression suffisant")
        
        outliers_count = len(analysis_result['outliers'])
        if outliers_count > data_count * 0.1:
            recommendations.append("⚠️ Nombreux outliers: évitez les modèles sensibles")
        
        if not recommendations:
            recommendations.append("✅ Configuration standard recommandée")
        
        for rec in recommendations:
            st.info(rec)
    
    # Options avancées (collapsible)
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("🔧 Options Avancées", expanded=False):
        adv_col1, adv_col2 = st.columns(2)
        
        with adv_col1:
            st.markdown("#### 📊 Métriques d'Évaluation")
            
            use_composite_score = st.checkbox(
                "Score Composite (recommandé)",
                value=True,
                help="Combine MAPE, MAD et Tracking Signal"
            )
            
            show_confidence_intervals = st.checkbox(
                "Intervalles de confiance",
                value=False,
                help="Afficher les bandes d'incertitude (si disponible)"
            )
        
        with adv_col2:
            st.markdown("#### ⚙️ Performance")
            
            parallel_processing = st.checkbox(
                "Traitement parallèle",
                value=True,
                help="Accélère l'entraînement des modèles"
            )
            
            detailed_diagnostics = st.checkbox(
                "Diagnostics détaillés", 
                value=False,
                help="Analyses approfondies des résidus"
            )
        
        # Sauvegarder les options avancées
        st.session_state['advanced_options'] = {
            'use_composite_score': use_composite_score,
            'show_confidence_intervals': show_confidence_intervals,
            'parallel_processing': parallel_processing,
            'detailed_diagnostics': detailed_diagnostics
        }
    
    # Boutons de navigation
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("⬅️ Retour Analyse", use_container_width=True):
            st.switch_page("pages/2_🔍_Data_Analysis.py")
    
    with col_btn3:
        if selected_models:
            if st.button("➡️ Générer Prévisions", type="primary", use_container_width=True):
                st.switch_page("pages/4_📊_Results.py")
        else:
            st.button("⚠️ Sélectionnez des modèles", disabled=True, use_container_width=True)

def render_sidebar():
    """Sidebar avec résumé configuration"""
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # Modèles sélectionnés
        selected_models = st.session_state.get('selected_models', [])
        if selected_models:
            st.success(f"✅ {len(selected_models)} modèles sélectionnés")
            
            for model in selected_models:
                st.markdown(f"- {model}")
        else:
            st.info("🔄 Sélection en cours...")
        
        st.markdown("---")
        
        # Paramètres
        forecast_horizon = st.session_state.get('forecast_horizon', 6)
        validation_months = st.session_state.get('validation_months', 6)
        
        st.markdown("**📅 Paramètres:**")
        st.info(f"""
        🔮 **Prévisions**: {forecast_horizon} mois  
        ✅ **Validation**: {validation_months} mois
        """)
        
        st.markdown("---")
        
        # Guide modèles
        st.markdown("### 🎯 Guide Modèles")
        st.markdown("""
        - **Random Forest**: Polyvalent, robuste
        - **XGBoost**: Performance maximale
        - **Prophet**: Saisonnalité forte
        - **ARIMA**: Analyse classique
        - **Exp. Smoothing**: Simple, efficace
        - **Linear Reg.**: Tendances linéaires
        - **Moving Avg.**: Prévisions rapides
        """)

if __name__ == "__main__":
    render_sidebar()
    main()