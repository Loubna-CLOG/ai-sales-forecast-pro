"""
📈 Prévisions Futures - Page 5
Visualisation des prévisions avec graphiques interactifs et tableaux détaillés
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import sys
import os

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import (
    load_css, render_header, render_alert, render_progress_workflow, 
    render_metric_card, render_status_badge
)

# Configuration de la page
st.set_page_config(
    page_title="Forecasts - AI Sales Forecast",
    page_icon="📈",
    layout="wide"
)

# Chargement du CSS
load_css()

def create_forecast_charts(historical_data, forecasts, champion_model, horizon):
    """Crée les graphiques de prévisions"""
    
    # Graphique principal: Historique + Prévisions
    fig_main = go.Figure()
    
    # Données historiques
    fig_main.add_trace(go.Scatter(
        x=historical_data['Date'],
        y=historical_data['Ventes'],
        mode='lines+markers',
        name='Historique',
        line=dict(color='#1F2937', width=2),
        marker=dict(size=6)
    ))
    
    # Prévisions du champion
    champion_data = forecasts.get(champion_model, {})
    if champion_data.get('status') == 'success':
        champion_forecasts = champion_data.get('forecast', [])
    else:
        champion_forecasts = []
    if champion_forecasts:
        # Dates futures
        last_date = historical_data['Date'].max()
        future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(len(champion_forecasts))]
        
        fig_main.add_trace(go.Scatter(
            x=future_dates,
            y=champion_forecasts,
            mode='lines+markers',
            name=f'👑 Prévisions ({champion_model.replace("_", " ")})',
            line=dict(color='#FFD700', width=3, dash='dash'),  # OR pour champion
            marker=dict(size=8, symbol='star', color='#FFD700')  # Marqueur OR aussi
        ))
        
        # Note: Ligne de séparation supprimée pour éviter les conflits Plotly/Pandas
    
    fig_main.update_layout(
        title=f'📈 Historique et Prévisions de Ventes ({horizon} mois)',
        xaxis_title='Date',
        yaxis_title='Ventes (unités)',
        height=500,
        hovermode='x unified',
        showlegend=True
    )
    
    # Graphique comparaison multi-modèles
    fig_multi = go.Figure()
    
    # Créer les dates futures pour le graphique multi-modèles
    last_date = historical_data['Date'].max()
    future_dates_multi = [last_date + pd.DateOffset(months=i+1) for i in range(horizon)]
    
    # Ajouter prévisions de chaque modèle
    colors = ['#33949A', '#C3AA13', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#06B6D4']
    
    for i, (model, model_data) in enumerate(forecasts.items()):
        if model_data.get('status') == 'success':
            model_forecasts = model_data.get('forecast', [])
            if model_forecasts:
                model_display = model.replace('_', ' ')
                
                # CHAMPION EN OR PRIORITAIRE
                if model == champion_model:
                    color = '#FFD700'  # Or pour champion 👑
                    model_display = f"👑 {model_display}"  # Ajouter icône champion
                else:
                    color = colors[i % len(colors)]
                
                fig_multi.add_trace(go.Scatter(
                    x=future_dates_multi,
                    y=model_forecasts,
                    mode='lines+markers',
                    name=model_display,
                    line=dict(color=color, width=2),
                    marker=dict(size=6)
                ))
    
    fig_multi.update_layout(
        title='🔄 Comparaison Multi-Modèles',
        xaxis_title='Date',
        yaxis_title='Ventes (unités)', 
        height=400,
        showlegend=True
    )
    
    return fig_main, fig_multi

def create_forecasts_table(forecasts, champion_model, horizon, last_historical_date=None):
    """Crée le tableau détaillé des prévisions"""
    
    # Dates futures basées sur la dernière date historique
    if last_historical_date is not None:
        base_date = last_historical_date
    else:
        base_date = datetime.now()
    
    future_dates = [base_date + pd.DateOffset(months=i+1) for i in range(horizon)]
    
    # Préparer les données
    table_data = []
    
    for i, date in enumerate(future_dates):
        row = {
            'Mois': date.strftime('%Y-%m'),
            'Date': date.strftime('%B %Y')
        }
        
        # Ajouter prévisions de chaque modèle
        for model, model_data in forecasts.items():
            model_display = model.replace('_', ' ')
            if model_data.get('status') == 'success':
                model_forecasts = model_data.get('forecast', [])
                if model_forecasts and i < len(model_forecasts):
                    row[model_display] = f"{model_forecasts[i]:,.0f}"
                else:
                    row[model_display] = "N/A"
            else:
                row[model_display] = "Erreur"
        
        table_data.append(row)
    
    df_forecasts = pd.DataFrame(table_data)
    
    return df_forecasts

def calculate_forecast_statistics(forecasts, champion_model):
    """Calcule les statistiques des prévisions"""
    
    champion_data = forecasts.get(champion_model, {})
    if champion_data.get('status') == 'success':
        champion_forecasts = champion_data.get('forecast', [])
    else:
        champion_forecasts = []
    
    if not champion_forecasts:
        return {}
    
    stats = {
        'total': sum(champion_forecasts),
        'average': np.mean(champion_forecasts),
        'min': min(champion_forecasts),
        'max': max(champion_forecasts),
        'std': np.std(champion_forecasts),
        'trend': 'croissante' if champion_forecasts[-1] > champion_forecasts[0] else 'décroissante'
    }
    
    return stats

def main():
    """Page principale des prévisions"""
    
    # Vérifier prérequis
    if 'forecast_results' not in st.session_state:
        render_header()
        render_alert(
            "⚠️ Veuillez d'abord générer les résultats.", 
            "warning"
        )
        
        if st.button("⬅️ Retour Résultats", type="primary"):
            st.switch_page("pages/4_📊_Results.py")
        return
    
    # Header
    render_header()
    
    # Respiration visuelle
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Progress workflow
    render_progress_workflow(5, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Récupérer les données
    results = st.session_state['forecast_results']
    analysis_result = st.session_state['analysis_result']
    
    champion_model = results['champion_model']
    future_forecasts = results['future_forecasts']
    historical_data = analysis_result['cleaned_data']
    horizon = st.session_state.get('forecast_horizon', 6)
    
    # Titre de la section
    st.markdown(f"""
        <div class="fade-in">
            <h2>📈 Prévisions de Ventes Futures</h2>
            <p style="color: #6B7280; margin-bottom: 2rem;">
                Projections sur {horizon} mois avec le modèle champion : <strong>{champion_model.replace('_', ' ')}</strong>
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Statistiques des prévisions
    forecast_stats = calculate_forecast_statistics(future_forecasts, champion_model)
    
    if forecast_stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            render_metric_card(
                f"💰 Total {horizon} mois",
                f"{forecast_stats['total']:,.0f}",
                color="primary"
            )
        
        with col2:
            render_metric_card(
                "📊 Moyenne mensuelle",
                f"{forecast_stats['average']:,.0f}",
                color="success"
            )
        
        with col3:
            render_metric_card(
                "📈 Tendance",
                forecast_stats['trend'].title(),
                color="success" if forecast_stats['trend'] == 'croissante' else "warning"
            )
        
        with col4:
            variation = (forecast_stats['max'] - forecast_stats['min']) / forecast_stats['average'] * 100
            render_metric_card(
                "📊 Variation",
                f"{variation:.1f}%",
                color="success" if variation < 20 else "warning"
            )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Graphiques de prévisions
    fig_main, fig_multi = create_forecast_charts(
        historical_data, 
        future_forecasts, 
        champion_model, 
        horizon
    )
    
    # Graphique principal en pleine largeur
    st.plotly_chart(fig_main, use_container_width=True)
    
    # Onglets pour différentes vues
    tab1, tab2, tab3 = st.tabs(["📊 Tableau Détaillé", "🔄 Comparaison Modèles", "📈 Analyse"])
    
    with tab1:
        # Tableau des prévisions
        st.markdown("### 📋 Prévisions Détaillées par Modèle")
        
        last_historical_date = historical_data['Date'].max()
        df_forecasts = create_forecasts_table(future_forecasts, champion_model, horizon, last_historical_date)
        
        # Mise en évidence du champion
        champion_display = champion_model.replace('_', ' ')
        
        st.dataframe(
            df_forecasts,
            use_container_width=True,
            height=400
        )
        
        # Résumé du champion
        if champion_display in df_forecasts.columns:
            champion_values = []
            for _, row in df_forecasts.iterrows():
                try:
                    value = float(row[champion_display].replace(',', ''))
                    champion_values.append(value)
                except:
                    pass
            
            if champion_values:
                st.markdown(f"""
                **👑 Résumé Champion ({champion_display}):**
                - **Total**: {sum(champion_values):,.0f} unités
                - **Moyenne**: {np.mean(champion_values):,.0f} unités/mois
                - **Min/Max**: {min(champion_values):,.0f} - {max(champion_values):,.0f} unités
                """)
    
    with tab2:
        # Graphique comparaison
        st.markdown("### 🔄 Comparaison entre Modèles")
        st.plotly_chart(fig_multi, use_container_width=True)
        
        # Analyse des écarts
        if len(future_forecasts) > 1:
            st.markdown("### 📊 Analyse des Écarts")
            
            all_forecasts = []
            model_names = []
            
            for model, forecast_data in future_forecasts.items():
                if forecast_data.get('status') == 'success':
                    forecasts = forecast_data.get('forecast', [])
                    if forecasts:
                        all_forecasts.extend(forecasts)
                        model_names.extend([model.replace('_', ' ')] * len(forecasts))
            
            if all_forecasts:
                df_comparison = pd.DataFrame({
                    'Modèle': model_names,
                    'Prévision': all_forecasts
                })
                
                # Box plot des prévisions
                fig_box = px.box(
                    df_comparison, 
                    x='Modèle', 
                    y='Prévision',
                    title='📦 Distribution des Prévisions par Modèle'
                )
                fig_box.update_layout(height=400)
                st.plotly_chart(fig_box, use_container_width=True)
                
                # Statistiques comparatives
                stats_comparison = df_comparison.groupby('Modèle')['Prévision'].agg([
                    'mean', 'std', 'min', 'max'
                ]).round(0)
                
                st.markdown("**📊 Statistiques Comparatives:**")
                st.dataframe(stats_comparison, use_container_width=True)
    
    with tab3:
        # Analyse approfondie
        st.markdown("### 🎯 Analyse des Prévisions")
        
        col_analysis1, col_analysis2 = st.columns(2)
        
        with col_analysis1:
            if forecast_stats:
                st.markdown("**📈 Tendance et Patterns:**")
                
                champion_data = future_forecasts[champion_model]
                if champion_data.get('status') == 'success':
                    champion_forecasts = champion_data.get('forecast', [])
                else:
                    champion_forecasts = []
                
                # Calcul de la tendance
                if len(champion_forecasts) > 1:
                    trend_slope = (champion_forecasts[-1] - champion_forecasts[0]) / len(champion_forecasts)
                    
                    st.markdown(f"""
                    - **Direction**: {forecast_stats['trend'].title()}
                    - **Pente**: {trend_slope:+.0f} unités/mois
                    - **Volatilité**: {forecast_stats['std']:.0f} (σ)
                    - **Coefficient de variation**: {(forecast_stats['std']/forecast_stats['average']*100):.1f}%
                    """)
                    
                    # Saisonnalité détectée
                    if len(champion_forecasts) >= 3:
                        seasonality = max(champion_forecasts) - min(champion_forecasts)
                        st.markdown(f"- **Amplitude saisonnière**: {seasonality:,.0f} unités")
                
                # Recommandations
                st.markdown("**💡 Recommandations:**")
                if forecast_stats['trend'] == 'croissante':
                    st.success("📈 Tendance positive détectée - Planifiez une augmentation des capacités")
                else:
                    st.warning("📉 Tendance descendante - Surveillez les facteurs de marché")
                
                cv = forecast_stats['std'] / forecast_stats['average']
                if cv < 0.1:
                    st.info("📊 Prévisions stables - Planification facilitée")
                elif cv > 0.2:
                    st.warning("⚠️ Forte variabilité - Préparez des plans de contingence")
        
        with col_analysis2:
            st.markdown("**🎯 Intervalles de Confiance Estimés:**")
            
            if champion_forecasts:
                # Calcul d'intervalles approximatifs (± 1 écart-type)
                confidence_data = []
                
                for i, forecast in enumerate(champion_forecasts):
                    date = (datetime.now().replace(day=1) + pd.DateOffset(months=i+1)).strftime('%Y-%m')
                    lower = max(0, forecast - forecast_stats['std'])
                    upper = forecast + forecast_stats['std']
                    
                    confidence_data.append({
                        'Mois': date,
                        'Prévision': f"{forecast:,.0f}",
                        'Interval Bas': f"{lower:,.0f}",
                        'Interval Haut': f"{upper:,.0f}"
                    })
                
                df_confidence = pd.DataFrame(confidence_data)
                st.dataframe(df_confidence, use_container_width=True)
                
                st.caption("💡 Intervalles basés sur l'écart-type historique (approximation)")
    
    # Insights et recommandations
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🧠 Insights Clés")
    
    col_insight1, col_insight2 = st.columns(2)
    
    with col_insight1:
        # Comparaison avec historique
        historical_avg = historical_data['Ventes'].mean()
        forecast_avg = forecast_stats.get('average', 0)
        
        if forecast_avg > 0:
            growth = (forecast_avg - historical_avg) / historical_avg * 100
            
            st.markdown(f"""
            **📊 Comparaison Historique:**
            - **Moyenne historique**: {historical_avg:,.0f} unités/mois
            - **Moyenne prévue**: {forecast_avg:,.0f} unités/mois
            - **Évolution**: {growth:+.1f}% {"📈" if growth > 0 else "📉"}
            """)
    
    with col_insight2:
        st.markdown(f"""
        **🎯 Points d'Attention:**
        - Modèle basé sur **{len(historical_data)} mois** d'historique
        - Champion sélectionné: **{champion_model.replace('_', ' ')}**
        - Fiabilité: {"Élevée" if forecast_stats.get('std', 0) / forecast_stats.get('average', 1) < 0.2 else "Moyenne"}
        - Horizon: **{horizon} mois** (recommandé ≤ 12 mois)
        """)
    
    # Boutons de navigation
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("⬅️ Retour Résultats", use_container_width=True):
            st.switch_page("pages/4_📊_Results.py")
    
    with col_btn3:
        if st.button("➡️ Exporter les Données", type="primary", use_container_width=True):
            st.switch_page("pages/6_💾_Export.py")

def render_sidebar():
    """Sidebar avec résumé prévisions"""
    with st.sidebar:
        st.markdown("### 📈 Prévisions")
        
        if 'forecast_results' in st.session_state:
            results = st.session_state['forecast_results'] 
            champion = results['champion_model'].replace('_', ' ')
            champion_data = results['future_forecasts'][results['champion_model']]
            if champion_data.get('status') == 'success':
                forecasts = champion_data.get('forecast', [])
            else:
                forecasts = []
            horizon = st.session_state.get('forecast_horizon', 6)
            
            st.success("🔮 Prévisions futures générées par l'IA - Planifiez en toute confiance !")
            
            # Champion et horizon
            st.markdown(f"**👑 Champion:**")
            st.info(f"{champion}")
            
            st.markdown(f"**📅 Horizon:** {horizon} mois")
            
            # Statistiques rapides
            if forecasts:
                total = sum(forecasts)
                average = np.mean(forecasts)
                
                st.markdown("**📊 Résumé:**")
                st.metric("Total prévu", f"{total:,.0f}")
                st.metric("Moyenne/mois", f"{average:,.0f}")
                
                # Tendance
                if forecasts[-1] > forecasts[0]:
                    st.success("📈 Excellente nouvelle : Tendance de croissance détectée !")
                else:
                    st.warning("📊 Attention : Tendance baissière détectée - Ajustez votre stratégie")
        
        else:
            st.info("🔄 En attente de résultats...")
        
        st.markdown("---")
        
        # Guide prévisions
        st.markdown("### 💡 Guide Prévisions")
        st.markdown("""
        **Fiabilité par horizon:**
        - 1-3 mois: Très fiable
        - 4-6 mois: Fiable  
        - 7-12 mois: Moins fiable
        - >12 mois: Indicatif
        
        **Facteurs à considérer:**
        - Saisonnalité business
        - Événements exceptionnels
        - Évolutions marché
        - Lancements produits
        """)

if __name__ == "__main__":
    render_sidebar()
    main()