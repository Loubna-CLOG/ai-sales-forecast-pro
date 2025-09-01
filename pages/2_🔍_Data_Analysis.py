"""
🔍 Analyse des Données - Page 2  
Diagnostic automatique et nettoyage professionnel des données
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
import os
from scipy import stats

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import (
    load_css, render_header, render_alert, render_progress_workflow, 
    render_metric_card, render_status_badge
)

try:
    from professional_data_cleaner import ProfessionalDataCleaner
    CLEANER_AVAILABLE = True
except ImportError:
    CLEANER_AVAILABLE = False

# Configuration de la page
st.set_page_config(
    page_title="Data Analysis - AI Sales Forecast",
    page_icon="🔍",
    layout="wide"
)

# Chargement du CSS
load_css()

def perform_data_analysis(df):
    """Effectue une analyse complète des données"""
    
    # Auto-détection des colonnes
    date_col = None
    sales_col = None
    
    for col in df.columns:
        if any(d in col.lower() for d in ['date', 'period', 'mois']):
            date_col = col
        elif any(s in col.lower() for s in ['vente', 'sales', 'chiffre']):
            sales_col = col
    
    if not date_col or not sales_col:
        return None, "Colonnes Date et Ventes requises"
    
    # Nettoyage de base
    df = df.rename(columns={date_col: 'Date', sales_col: 'Ventes'})
    df['Date'] = pd.to_datetime(df['Date'])
    df['Ventes'] = pd.to_numeric(df['Ventes'], errors='coerce')
    df = df.dropna().sort_values('Date').reset_index(drop=True)
    
    # Statistiques descriptives
    stats = {
        'count': len(df),
        'start_date': df['Date'].min(),
        'end_date': df['Date'].max(),
        'mean_sales': df['Ventes'].mean(),
        'median_sales': df['Ventes'].median(),
        'std_sales': df['Ventes'].std(),
        'min_sales': df['Ventes'].min(),
        'max_sales': df['Ventes'].max(),
        'cv': df['Ventes'].std() / df['Ventes'].mean() if df['Ventes'].mean() > 0 else 0
    }
    
    # Nettoyage professionnel si disponible
    cleaning_report = ""
    cleaned_df = df.copy()
    outliers = pd.DataFrame()  # Vide par défaut
    workflow_results = None
    
    if CLEANER_AVAILABLE:
        try:
            cleaner = ProfessionalDataCleaner()
            workflow_results = cleaner.comprehensive_cleaning_workflow(df, 'Ventes')
            cleaned_df = workflow_results['cleaned_data']
            
            # Extraire les vraies informations du workflow professionnel
            best_method = workflow_results.get('best_method', {})
            method_name = best_method.get('method', 'Automatique')
            outliers_corrected = best_method.get('outliers_corrected', [])
            
            # Si pas d'outliers dans best_method, chercher dans validation_results
            if not outliers_corrected and 'validation' in workflow_results:
                validation = workflow_results.get('validation', {})
                if method_name in validation:
                    method_results = validation[method_name]
                    changes_made = method_results.get('changes_made', {})
                    outliers_corrected = changes_made.get('outliers_corrected', [])
            
            # Calculer les interpolations réelles
            interpolations_added = len(cleaned_df) - len(df)
            interpolations = []  # Pas utilisé pour l'affichage, on utilise interpolations_added
            
            # Créer le DataFrame des outliers à partir des corrections
            if outliers_corrected:
                outliers_data = []
                for outlier_info in outliers_corrected:
                    if isinstance(outlier_info, dict) and 'date' in outlier_info:
                        outliers_data.append({
                            'Date': pd.to_datetime(outlier_info['date']),
                            'Ventes': outlier_info.get('original_value', 0)
                        })
                outliers = pd.DataFrame(outliers_data) if outliers_data else pd.DataFrame()
            
            # Rapport détaillé avec toutes les informations
            cleaning_report = f"""
🔧 **Nettoyage Professionnel Appliqué - Workflow Complet**

📊 **Données**: {len(df)} → {len(cleaned_df)} mois ({len(cleaned_df) - len(df):+d})
🎯 **Méthode sélectionnée**: {method_name} (score: {best_method.get('score', 0):.1f}/100)
⚠️ **Outliers corrigés**: {len(outliers_corrected)} valeurs aberrantes
📈 **Interpolations**: {interpolations_added} mois manquants remplis
✅ **Qualité finale**: Optimisée

**Détails des corrections:**
"""
            
            # Ajouter détails outliers si présents
            if outliers_corrected:
                cleaning_report += "\n**🔧 Outliers corrigés:**\n"
                for outlier in outliers_corrected[:5]:  # Max 5 pour éviter surcharge
                    if isinstance(outlier, dict) and 'date' in outlier:
                        cleaning_report += f"- {outlier['date']}: {outlier.get('original_value', 0):,.0f} → {outlier.get('corrected_value', 0):,.0f}\n"
            
            # Ajouter détails interpolations si présents
            if interpolations:
                cleaning_report += "\n**📈 Valeurs interpolées:**\n"
                for interp in interpolations[:5]:  # Max 5 pour éviter surcharge
                    if isinstance(interp, dict) and 'date' in interp:
                        cleaning_report += f"- {interp['date']}: {interp.get('interpolated_value', 0):,.0f} (méthode: {interp.get('method', 'auto')})\n"
            
        except Exception as e:
            # Fallback : détection outliers simple
            Q1 = df['Ventes'].quantile(0.25)
            Q3 = df['Ventes'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = df[(df['Ventes'] < lower_bound) | (df['Ventes'] > upper_bound)]
            
            cleaning_report = f"⚠️ Nettoyage de base appliqué (erreur module avancé: {str(e)})"
    else:
        # Fallback : détection outliers simple
        Q1 = df['Ventes'].quantile(0.25)
        Q3 = df['Ventes'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df['Ventes'] < lower_bound) | (df['Ventes'] > upper_bound)]
        
        cleaning_report = "⚠️ Nettoyage de base appliqué (module avancé indisponible)"
    
    return {
        'original_data': df,
        'cleaned_data': cleaned_df, 
        'stats': stats,
        'outliers': outliers,
        'cleaning_report': cleaning_report,
        'workflow_results': workflow_results
    }, None

def create_analysis_charts(df, outliers=None):
    """Crée les graphiques d'analyse"""
    
    # Graphique principal - série temporelle
    fig_main = px.line(
        df, x='Date', y='Ventes',
        title='📈 Évolution des Ventes dans le Temps',
        labels={'Date': 'Date', 'Ventes': 'Ventes (unités)'}
    )
    
    # Ajouter les outliers si disponibles
    if outliers is not None and len(outliers) > 0:
        fig_main.add_scatter(
            x=outliers['Date'], 
            y=outliers['Ventes'],
            mode='markers',
            name='Outliers détectés',
            marker=dict(color='red', size=8, symbol='x')
        )
    
    fig_main.update_layout(
        height=400,
        showlegend=True,
        hovermode='x unified'
    )
    
    # Graphique de distribution
    fig_dist = px.histogram(
        df, x='Ventes',
        title='📊 Distribution des Ventes',
        labels={'Ventes': 'Ventes (unités)', 'count': 'Fréquence'},
        nbins=20
    )
    fig_dist.update_layout(height=300)
    
    # Box plot
    fig_box = px.box(
        df, y='Ventes',
        title='📦 Analyse des Valeurs Extrêmes',
        labels={'Ventes': 'Ventes (unités)'}
    )
    fig_box.update_layout(height=300)
    
    return fig_main, fig_dist, fig_box

def main():
    """Page principale d'analyse"""
    
    # Vérifier si des données sont disponibles
    if 'uploaded_data' not in st.session_state:
        render_header()
        render_alert(
            "⚠️ Aucune donnée trouvée. Veuillez d'abord uploader vos données.", 
            "warning"
        )
        
        if st.button("⬅️ Retour à l'Upload", type="primary"):
            st.switch_page("pages/1_📁_Upload_Data.py")
        return
    
    # Header
    render_header()
    
    # Progress workflow
    render_progress_workflow(2, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Analyse des données
    df = st.session_state['uploaded_data']
    
    with st.spinner("🔍 Analyse des données en cours..."):
        analysis_result, error = perform_data_analysis(df)
    
    if error:
        render_alert(f"❌ Erreur d'analyse: {error}", "error")
        return
    
    # Sauvegarder les résultats dans la session
    st.session_state['analysis_result'] = analysis_result
    
    # Titre de la section
    st.markdown("""
        <div class="fade-in">
            <h2>🔍 Analyse et Diagnostic des Données</h2>
            <p style="color: #6B7280; margin-bottom: 2rem;">
                Analyse automatique de la qualité de vos données avec diagnostic professionnel.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Métriques principales
    stats = analysis_result['stats']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        render_metric_card(
            "📅 Période d'analyse",
            f"{stats['count']} mois",
            color="primary"
        )
    
    with col2:
        # Calculer le delta de façon sécurisée
        if stats['median_sales'] > 0:
            pct_diff = ((stats['mean_sales'] - stats['median_sales']) / stats['median_sales'] * 100)
            delta_text = f"+{pct_diff:.1f}% vs médiane" if pct_diff > 0 else f"{pct_diff:.1f}% vs médiane"
        else:
            delta_text = None
            
        # Utiliser st.metric au lieu de render_metric_card pour éviter les problèmes d'affichage HTML
        if delta_text:
            # Extraire la valeur numérique du delta pour st.metric
            if "+" in delta_text:
                delta_value = f"+{pct_diff:.1f}%"
            else:
                delta_value = f"{pct_diff:.1f}%"
            
            st.metric(
                label="📈 Ventes moyennes",
                value=f"{stats['mean_sales']:,.0f}",
                delta=delta_value,
                help="Ventes moyennes par mois"
            )
        else:
            st.metric(
                label="📈 Ventes moyennes", 
                value=f"{stats['mean_sales']:,.0f}",
                help="Ventes moyennes par mois"
            )
    
    with col3:
        render_metric_card(
            "📊 Variabilité (CV)",
            f"{stats['cv']:.1%}",
            color="warning" if stats['cv'] > 0.3 else "success"
        )
    
    with col4:
        # Détection robuste des outliers pour les métriques
        workflow_results = analysis_result.get('workflow_results')
        if workflow_results:
            best_method = workflow_results.get('best_method', {})
            professional_outliers = best_method.get('outliers_corrected', [])
            outliers_count = len(professional_outliers)
            
            # Si pas d'outliers dans best_method, chercher dans validation_results
            if outliers_count == 0 and 'validation' in workflow_results:
                validation = workflow_results.get('validation', {})
                best_method_name = best_method.get('method')
                if best_method_name and best_method_name in validation:
                    method_results = validation[best_method_name]
                    changes_made = method_results.get('changes_made', {})
                    professional_outliers = changes_made.get('outliers_corrected', [])
                    outliers_count = len(professional_outliers)
        else:
            # Fallback: détection IQR + extrêmes pour métriques précises
            original_data = analysis_result['original_data']
            Q1 = original_data['Ventes'].quantile(0.25)
            Q3 = original_data['Ventes'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Combiner IQR et détection d'extrêmes
            iqr_outliers = original_data[(original_data['Ventes'] < lower_bound) | (original_data['Ventes'] > upper_bound)]
            extreme_outliers = original_data[(original_data['Ventes'] < 1000) | (original_data['Ventes'] > 10000)]
            combined_outliers = pd.concat([iqr_outliers, extreme_outliers]).drop_duplicates()
            outliers_count = len(combined_outliers)
            
        render_metric_card(
            "⚠️ Outliers détectés",
            f"{outliers_count}",
            color="error" if outliers_count > 0 else "success"
        )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Rapport de nettoyage
    col_report1, col_report2 = st.columns([2, 1])
    
    with col_report1:
        st.markdown("### 📋 Rapport de Diagnostic")
        
        # Informations générales
        period_start = stats['start_date'].strftime('%Y-%m')
        period_end = stats['end_date'].strftime('%Y-%m')
        
        # Utiliser les données nettoyées pour les statistiques d'affichage  
        cleaned_data = analysis_result['cleaned_data']
        cleaned_min = cleaned_data['Ventes'].min()
        cleaned_max = cleaned_data['Ventes'].max()
        
        report_text = f"""
📊 **Données analysées**: {stats['count']} mois de ventes  
📅 **Période**: {period_start} à {period_end}  
💰 **Ventes** (après nettoyage): {cleaned_min:,.0f} - {cleaned_max:,.0f} unités  
📈 **Moyenne**: {stats['mean_sales']:,.0f} unités/mois  
📊 **Médiane**: {stats['median_sales']:,.0f} unités/mois  

{analysis_result['cleaning_report']}
"""
        
        st.markdown(report_text)
    
    with col_report2:
        # Évaluation qualité
        st.markdown("### 🎯 Évaluation Qualité")
        
        # Score de qualité basique
        quality_score = 100
        if stats['cv'] > 0.5:
            quality_score -= 20
        if outliers_count > stats['count'] * 0.1:
            quality_score -= 15
        if stats['count'] < 18:
            quality_score -= 25
        
        quality_status = "excellent" if quality_score >= 80 else "good" if quality_score >= 60 else "acceptable"
        
        # Badge de qualité séparé pour éviter les problèmes d'affichage HTML
        quality_color = "#10B981" if quality_score >= 80 else "#F59E0B" if quality_score >= 60 else "#EF4444"
        quality_text = "🟢 EXCELLENT" if quality_score >= 80 else "🟡 BON" if quality_score >= 60 else "🔴 ACCEPTABLE"
        
        st.markdown(f"""
            <div class="metric-card fade-in">
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem; font-weight: 700; color: #33949A; margin-bottom: 0.5rem;">
                        {quality_score}/100
                    </div>
                    <div style="background: {quality_color}20; color: {quality_color}; 
                                padding: 0.5rem 1rem; border-radius: 20px; text-align: center; 
                                font-weight: 600; font-size: 0.9rem; margin: 0.5rem 0;">
                        {quality_text}
                    </div>
                    <p style="color: #6B7280; margin-top: 0.5rem; font-size: 0.9rem;">
                        Qualité des données
                    </p>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    # Graphiques d'analyse
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("### 📊 Visualisations")
    
    fig_main, fig_dist, fig_box = create_analysis_charts(
        analysis_result['cleaned_data'], 
        analysis_result['outliers']
    )
    
    # Graphique principal en pleine largeur
    st.plotly_chart(fig_main, use_container_width=True)
    
    # Graphiques secondaires côte à côte
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col_chart2:
        st.plotly_chart(fig_box, use_container_width=True)
    
    # Détails des outliers - utiliser les résultats professionnels si disponibles
    display_outliers = False
    outliers_to_show = []
    
    # Priorité aux outliers du nettoyage professionnel
    workflow_results = analysis_result.get('workflow_results')
    if workflow_results:
        best_method = workflow_results.get('best_method', {})
        professional_outliers = best_method.get('outliers_corrected', [])
        
        # Si pas d'outliers dans best_method, chercher dans validation_results
        if not professional_outliers and 'validation' in workflow_results:
            validation = workflow_results.get('validation', {})
            best_method_name = best_method.get('method')
            if best_method_name and best_method_name in validation:
                method_results = validation[best_method_name]
                changes_made = method_results.get('changes_made', {})
                professional_outliers = changes_made.get('outliers_corrected', [])
        
        if professional_outliers:
            display_outliers = True
            for outlier_info in professional_outliers:
                if isinstance(outlier_info, dict) and 'date' in outlier_info:
                    outliers_to_show.append({
                        'Date': outlier_info['date'],
                        'Valeur Originale': f"{outlier_info.get('original_value', 0):,.0f}",
                        'Valeur Corrigée': f"{outlier_info.get('corrected_value', 0):,.0f}",
                        'Correction': "Automatique"
                    })
    
    # Fallback aux outliers de base si pas de nettoyage professionnel
    elif len(analysis_result['outliers']) > 0:
        display_outliers = True
        outliers_df = analysis_result['outliers'][['Date', 'Ventes']].copy()
        outliers_df['Date'] = outliers_df['Date'].dt.strftime('%Y-%m')
        
        for _, row in outliers_df.iterrows():
            outliers_to_show.append({
                'Date': row['Date'],
                'Valeur': f"{row['Ventes']:,.0f}",
                'Status': "Détecté"
            })
    
    # SYSTÈME UNIFIÉ - Utiliser les outliers détectés par le système principal
    if not display_outliers:
        # Récupérer les outliers du système de nettoyage professionnel 
        cleaning_result = analysis_result.get('cleaning_result', {})
        best_method_info = cleaning_result.get('best_method', {})
        outliers_corrected = best_method_info.get('outliers_corrected', [])
        
        if len(outliers_corrected) > 0:
            st.markdown("### ✅ Outliers Détectés et Corrigés par le Système Principal")
            st.info(f"🎯 Méthode utilisée: {best_method_info.get('method', 'zscore_robust')} (Standard industriel)")
            
            display_outliers = True
            outliers_to_show = []
            
            for outlier in outliers_corrected:
                outliers_to_show.append({
                    'Date': outlier.get('date', 'N/A'),
                    'Valeur': f"{outlier.get('original_value', 0):,.0f}",
                    'Type': "Système Principal",
                    'Déviation': f"Corrigé → {outlier.get('corrected_value', 0):,.0f}",
                    'Action': "✅ Corrigé Automatiquement"
                })
            
            st.success(f"✅ {len(outliers_corrected)} outliers détectés et corrigés par le système de nettoyage professionnel")
        
        else:
            # Mode Expert uniquement si VRAIMENT aucun outlier détecté
            st.markdown("### ⚠️ Détection d'Outliers - Mode Expert (Fallback)")
            st.info("🔍 Aucun outlier détecté par le système principal. Vérification alternative...")
            
            # Détection alternative simplifiée (seulement si nécessaire)
            original_data = analysis_result['original_data'].copy()
            Q1 = original_data['Ventes'].quantile(0.25)
            Q3 = original_data['Ventes'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            iqr_outliers = original_data[(original_data['Ventes'] < lower_bound) | (original_data['Ventes'] > upper_bound)]
            
            if len(iqr_outliers) > 0:
                display_outliers = True
                outliers_to_show = []
                
                st.warning(f"⚠️ {len(iqr_outliers)} outliers détectés par méthode alternative (IQR)")
                st.info(f"📊 Seuils IQR: {lower_bound:.0f} - {upper_bound:.0f}")
                
                for _, row in iqr_outliers.iterrows():
                    z_score = abs((row['Ventes'] - original_data['Ventes'].mean()) / original_data['Ventes'].std())
                    
                    outliers_to_show.append({
                        'Date': row['Date'].strftime('%Y-%m'),
                        'Valeur': f"{row['Ventes']:,.0f}",
                        'Type': f"IQR + Z-Score({z_score:.1f})",
                        'Déviation': f"{((row['Ventes'] - original_data['Ventes'].median()) / original_data['Ventes'].median() * 100):+.0f}%",
                        'Action': "⚠️ Détection Alternative"
                    })
            else:
                st.success("✅ Aucun outlier significatif détecté par les méthodes robustes")
    
    if display_outliers and outliers_to_show:
        st.markdown("### ⚠️ Valeurs Aberrantes Détectées")
        
        outliers_display_df = pd.DataFrame(outliers_to_show)
        st.dataframe(
            outliers_display_df,
            use_container_width=True,
            height=200
        )
        
        if workflow_results:
            st.success("✅ Ces valeurs aberrantes ont été automatiquement corrigées par le nettoyage professionnel.")
        else:
            st.warning("⚠️ Ces valeurs aberrantes ont été détectées et seront corrigées lors de l'entraînement des modèles.")
    
    # Boutons de navigation
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("⬅️ Retour Upload", use_container_width=True):
            st.switch_page("pages/1_📁_Upload_Data.py")
    
    with col_btn3:
        if st.button("➡️ Configuration Modèles", type="primary", use_container_width=True):
            st.switch_page("pages/3_⚙️_Model_Config.py")

def render_sidebar():
    """Sidebar avec résumé analyse"""
    with st.sidebar:
        st.markdown("### 🔍 Analyse des Données")
        
        if 'analysis_result' in st.session_state:
            result = st.session_state['analysis_result']
            stats = result['stats']
            
            st.success("✅ Analyse terminée")
            
            # Résumé rapide
            st.markdown("**📊 Résumé:**")
            st.info(f"""
📅 **{stats['count']} mois** de données  
💰 **{stats['mean_sales']:,.0f}** ventes/mois (moyenne)  
⚠️ **{len(result['outliers'])}** outliers détectés
""")
            
            # Qualité
            outliers_count = len(result['outliers'])
            quality_score = 100
            if stats['cv'] > 0.5:
                quality_score -= 20
            if outliers_count > stats['count'] * 0.1:
                quality_score -= 15
            if stats['count'] < 18:
                quality_score -= 25
            
            if quality_score >= 80:
                st.success(f"🟢 Excellente qualité ({quality_score}/100)")
            elif quality_score >= 60:
                st.warning(f"🟡 Bonne qualité ({quality_score}/100)")
            else:
                st.error(f"🔴 Qualité acceptable ({quality_score}/100)")
        
        else:
            st.info("🔄 Analyse en attente...")
        
        st.markdown("---")
        
        # Aide
        st.markdown("### 💡 Indicateurs Qualité")
        st.markdown("""
        - **CV < 30%** : Variabilité normale
        - **Outliers < 10%** : Peu d'aberrations  
        - **18+ mois** : Données suffisantes
        - **Score 80+** : Excellente qualité
        """)

if __name__ == "__main__":
    render_sidebar()
    main()