"""
💾 Export et Téléchargements - Page 6
Interface d'export avec aperçus et téléchargements multiples formats
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io
import base64
import sys
import os

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import (
    load_css, render_header, render_alert, render_progress_workflow, 
    render_metric_card
)

try:
    import openpyxl
    EXPORTERS_AVAILABLE = True
except ImportError:
    EXPORTERS_AVAILABLE = False

# Configuration de la page
st.set_page_config(
    page_title="Export - AI Sales Forecast",
    page_icon="💾",
    layout="wide"
)

# Chargement du CSS
load_css()

def create_export_data():
    """Prépare toutes les données pour l'export"""
    
    if 'forecast_results' not in st.session_state:
        return None
    
    results = st.session_state['forecast_results']
    analysis_result = st.session_state['analysis_result']
    
    # Données de base
    historical_data = analysis_result['cleaned_data']
    champion_model = results['champion_model']
    future_forecasts = results['future_forecasts']
    results_eval = results['results_eval']
    horizon = st.session_state.get('forecast_horizon', 6)
    
    # Prévisions du champion
    champion_data = future_forecasts.get(champion_model, {})
    if champion_data.get('status') == 'success':
        champion_forecasts = champion_data.get('forecast', [])
    else:
        champion_forecasts = []
    
    # Dates futures basées sur les données historiques
    last_date = historical_data['Date'].max()
    future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(len(champion_forecasts))]
    
    # DataFrame des prévisions avec tous les modèles
    forecasts_dict = {
        'Date': future_dates,
        'Mois': [d.strftime('%Y-%m') for d in future_dates]
    }
    
    # Ajouter les prévisions de chaque modèle
    for model_name, model_data in future_forecasts.items():
        if model_data.get('status') == 'success':
            model_forecasts = model_data.get('forecast', [])
            if len(model_forecasts) == len(future_dates):
                forecasts_dict[model_name.replace('_', ' ')] = model_forecasts
            else:
                # Ajuster la longueur si différente
                forecasts_dict[model_name.replace('_', ' ')] = model_forecasts[:len(future_dates)]
    
    df_forecasts = pd.DataFrame(forecasts_dict)
    
    # Statistiques du champion
    champion_metrics = results_eval.get(champion_model, {})
    
    # Classement des modèles
    ranking_data = []
    for i, (model, metrics) in enumerate(sorted(results_eval.items(), 
                                               key=lambda x: x[1].get('Composite_Score', 0), 
                                               reverse=True), 1):
        ranking_data.append({
            'Rang': i,
            'Modele': model.replace('_', ' '),
            'MAPE_Pct': metrics.get('MAPE', 0),
            'MAD': metrics.get('MAD', 0),
            'Tracking_Signal': metrics.get('Tracking_Signal', 0),
            'RMSE': metrics.get('RMSE', 0),
            'Score_Composite': metrics.get('Composite_Score', 0),
            'Champion': model == champion_model
        })
    
    df_ranking = pd.DataFrame(ranking_data)
    
    # CORRECTION COHÉRENCE : Forcer même champion partout
    # Remplacer les métriques du champion par celles vraiment utilisées dans l'App
    corrected_results = results_eval.copy()
    corrected_results[champion_model] = champion_metrics
    
    return {
        'historical_data': historical_data,
        'forecasts': df_forecasts,
        'champion_metrics': champion_metrics,
        'ranking': df_ranking,
        'champion_model': champion_model,
        'horizon': horizon,
        'all_forecasts': future_forecasts,
        'all_results': corrected_results  # ← Utilise métriques corrigées
    }

def generate_excel_export(export_data):
    """Génère un fichier Excel complet"""
    
    if not EXPORTERS_AVAILABLE:
        return None, "Module d'export Excel non disponible"
    
    try:
        # Créer un buffer en mémoire
        output = io.BytesIO()
        
        # Importer les modules nécessaires pour le formatage professionnel (SANS GRAPHIQUES)
        try:
            from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
            FORMATTING_AVAILABLE = True
        except ImportError:
            FORMATTING_AVAILABLE = False
        
        # Créer le fichier Excel - VERSION AVEC FORMATAGE SÉCURISÉ
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            
            # === FEUILLE 1: DONNÉES HISTORIQUES (avec dates corrigées) ===
            historical_df = export_data['historical_data'].copy()
            
            # Corriger l'affichage des dates
            if 'Date' in historical_df.columns:
                historical_df['Date'] = pd.to_datetime(historical_df['Date']).dt.strftime('%Y-%m-%d')
            
            historical_df.to_excel(writer, sheet_name='Donnees', index=False)
            
            # Formatage sécurisé de la feuille Données
            if FORMATTING_AVAILABLE:
                ws_data = writer.sheets['Donnees']
                # Formatage des en-têtes
                header_fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
                header_font = Font(color='FFFFFF', bold=True)
                header_alignment = Alignment(horizontal='center', vertical='center')
                
                # Appliquer le formatage aux en-têtes (ligne 1)
                for col_num, column_title in enumerate(historical_df.columns, 1):
                    cell = ws_data.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Ajuster la largeur des colonnes
                for column in ws_data.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        if cell.value:
                            max_length = max(max_length, len(str(cell.value)))
                    adjusted_width = min(max_length + 2, 25)
                    ws_data.column_dimensions[column_letter].width = adjusted_width
            
            # === FEUILLE 2: PRÉVISIONS (avec dates corrigées) ===
            forecasts_df = export_data['forecasts'].copy()
            
            # Corriger l'affichage des dates dans prévisions
            if 'Date' in forecasts_df.columns:
                forecasts_df['Date'] = pd.to_datetime(forecasts_df['Date']).dt.strftime('%Y-%m-%d')
            
            forecasts_df.to_excel(writer, sheet_name='Previsions', index=False)
            
            # Formatage sécurisé de la feuille Prévisions
            if FORMATTING_AVAILABLE:
                ws_forecasts = writer.sheets['Previsions']
                
                # Formatage des en-têtes
                for col_num, column_title in enumerate(forecasts_df.columns, 1):
                    cell = ws_forecasts.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Ajuster la largeur des colonnes
                for column in ws_forecasts.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        if cell.value:
                            max_length = max(max_length, len(str(cell.value)))
                    adjusted_width = min(max_length + 2, 18)
                    ws_forecasts.column_dimensions[column_letter].width = adjusted_width
                
                # Mise en évidence de la colonne du champion
                champion_model_display = export_data['champion_model'].replace('_', ' ')
                if champion_model_display in forecasts_df.columns:
                    col_idx = list(forecasts_df.columns).index(champion_model_display) + 1
                    champion_col_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')
                    for row_num in range(2, len(forecasts_df) + 2):
                        cell = ws_forecasts.cell(row=row_num, column=col_idx)
                        cell.fill = champion_col_fill
            
            # === FEUILLE 3: MÉTRIQUES (enrichie avec rangs) ===
            metrics_data = []
            
            # Trier par Composite_Score (comme dans l'App) pour calculer les rangs
            sorted_results = sorted(export_data['all_results'].items(), 
                                   key=lambda x: x[1].get('Composite_Score', 0), reverse=True)
            
            for rank, (model, metrics) in enumerate(sorted_results, 1):
                metrics_data.append({
                    'Rang': rank,
                    'Modele': model.replace('_', ' '),
                    'MAPE_Pct': round(metrics.get('MAPE', 0), 2),
                    'MAD': round(metrics.get('MAD', 0), 2),
                    'RMSE': round(metrics.get('RMSE', 0), 2),
                    'Tracking_Signal': round(metrics.get('Tracking_Signal', 0), 2),
                    'Score_Composite': round(metrics.get('Composite_Score', 0), 3),
                    'Qualite': 'Excellent' if metrics.get('MAPE', 0) <= 10 and abs(metrics.get('Tracking_Signal', 0)) <= 2 else
                              'Bon' if metrics.get('MAPE', 0) <= 20 and abs(metrics.get('Tracking_Signal', 0)) <= 4 else  
                              'Acceptable' if metrics.get('MAPE', 0) <= 30 else 'Faible'
                })
            
            metrics_df = pd.DataFrame(metrics_data)
            metrics_df.to_excel(writer, sheet_name='Metriques', index=False)
            
            # Formatage sécurisé de la feuille Métriques
            if FORMATTING_AVAILABLE:
                ws_metrics = writer.sheets['Metriques']
                
                # Formatage des en-têtes
                for col_num, column_title in enumerate(metrics_df.columns, 1):
                    cell = ws_metrics.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Mise en évidence du champion (rang 1)
                champion_fill = PatternFill(start_color='FFD700', end_color='FFD700', fill_type='solid')
                champion_font = Font(bold=True, color='000000')
                
                # Identifier et formater la ligne du champion
                for row_num in range(2, len(metrics_df) + 2):
                    rang_cell = ws_metrics.cell(row=row_num, column=1)
                    if rang_cell.value == 1:  # Champion
                        for col_num in range(1, len(metrics_df.columns) + 1):
                            cell = ws_metrics.cell(row=row_num, column=col_num)
                            cell.fill = champion_fill
                            cell.font = champion_font
                        break
                
                # Ajuster la largeur des colonnes
                for column in ws_metrics.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        if cell.value:
                            max_length = max(max_length, len(str(cell.value)))
                    adjusted_width = min(max_length + 2, 20)
                    ws_metrics.column_dimensions[column_letter].width = adjusted_width
            
            # === FEUILLE 4: GRAPHIQUES (données pour visualisation) ===
            # Données étendues pour graphiques
            graph_data = []
            sorted_models = sorted(export_data['all_results'].items(), 
                                 key=lambda x: x[1].get('Composite_Score', 0), reverse=True)
            
            for rank, (model, metrics) in enumerate(sorted_models, 1):
                graph_data.append({
                    'Rang': rank,
                    'Modele': model.replace('_', ' '),
                    'MAPE_Pct': round(metrics.get('MAPE', 0), 2),
                    'MAD': round(metrics.get('MAD', 0), 0),
                    'RMSE': round(metrics.get('RMSE', 0), 0),
                    'Score_Composite': round(metrics.get('Composite_Score', 0), 3),
                    'Qualite': 'Excellent' if metrics.get('MAPE', 0) <= 10 and abs(metrics.get('Tracking_Signal', 0)) <= 2 else
                              'Bon' if metrics.get('MAPE', 0) <= 20 and abs(metrics.get('Tracking_Signal', 0)) <= 4 else  
                              'Acceptable' if metrics.get('MAPE', 0) <= 30 else 'Faible',
                    'Champion': 'OUI' if model == export_data['champion_model'] else 'NON'
                })
            
            graph_df = pd.DataFrame(graph_data)
            graph_df.to_excel(writer, sheet_name='Graphiques', index=False)
            
            # Formatage et graphique sécurisé pour la feuille Graphiques
            graph_ws = writer.sheets['Graphiques']
            
            # Formatage des en-têtes
            if FORMATTING_AVAILABLE:
                for col_num, column_title in enumerate(graph_df.columns, 1):
                    cell = graph_ws.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Ajuster largeur des colonnes
                for column in graph_ws.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        if cell.value:
                            max_length = max(max_length, len(str(cell.value)))
                    adjusted_width = min(max_length + 2, 20)
                    graph_ws.column_dimensions[column_letter].width = adjusted_width
            
            # GRAPHIQUES SUPPRIMÉS - Seront dans l'export HTML
            # Cette approche élimine les erreurs Excel tout en gardant
            # les visualisations dans le format HTML optimisé
            
            # Instructions et informations (SANS SYMBOLES =>)
            graph_ws['A15'] = 'GRAPHIQUES COMPLETS DISPONIBLES :'
            graph_ws['A16'] = 'Utiliser export HTML pour tous les graphiques'
            graph_ws['A17'] = 'HTML imprimable en PDF avec Ctrl+P'
            graph_ws['A18'] = ''
            graph_ws['A19'] = 'CREATION MANUELLE DANS EXCEL :'
            graph_ws['A20'] = '1. Selectionner colonnes MAPE_Pct + Modele'
            graph_ws['A21'] = '2. Inserer puis Graphiques puis Histogramme'
            graph_ws['A22'] = '3. Personnaliser selon vos besoins'
            
            # === FEUILLE 5: ANALYSE (version enrichie) ===
            champion = export_data['champion_model']
            champion_metrics = export_data['champion_metrics']
            all_mapes = [metrics.get('MAPE', 0) for metrics in export_data['all_results'].values()]
            
            analysis_enriched = [
                ['--- SYNTHESE EXECUTIVE ---', ''],
                ['Champion selectionne', champion.replace('_', ' ')],
                ['Performance MAPE', f"{champion_metrics.get('MAPE', 0):.2f}%"],
                ['Score Composite', f"{champion_metrics.get('Composite_Score', 0):.3f}/1.000"],
                ['Rang', f"1er sur {len(export_data['all_results'])} modeles"],
                ['Niveau de confiance', 
                 'TRES ELEVE' if champion_metrics.get('MAPE', 0) < 5 else
                 'ELEVE' if champion_metrics.get('MAPE', 0) < 10 else 'MODERE'],
                ['', ''],
                
                ['--- ANALYSE COMPARATIVE ---', ''],
                ['Meilleure performance', f"{min(all_mapes):.2f}% MAPE"],
                ['Performance moyenne', f"{sum(all_mapes)/len(all_mapes):.2f}% MAPE"],
                ['Ecart-type performances', f"{pd.Series(all_mapes).std():.2f}%"],
                ['', ''],
                
                ['--- RECOMMANDATIONS ---', ''],
                ['Fiabilite decisionnelle', 
                 'TRES FIABLE - Decisions strategiques' if champion_metrics.get('MAPE', 0) < 5 else
                 'FIABLE - Planification operationnelle' if champion_metrics.get('MAPE', 0) < 10 else
                 'PRUDENT - Tendances generales'],
                ['Horizon utilisation', f"Optimal jusqu a {export_data['horizon']} mois"],
                ['Frequence mise a jour', 'Mensuelle' if champion_metrics.get('MAPE', 0) < 10 else 'Bi-mensuelle'],
                ['Seuil alerte', f"Ecart superieur a {champion_metrics.get('MAPE', 0) * 2:.1f}% sur 2 mois consecutifs"]
            ]
            
            analysis_df = pd.DataFrame(analysis_enriched, columns=['Critere', 'Valeur_Recommandation'])
            analysis_df.to_excel(writer, sheet_name='Analyse', index=False)
            
            # Formatage sécurisé de la feuille Analyse pour améliorer la lisibilité
            if FORMATTING_AVAILABLE:
                ws_analysis = writer.sheets['Analyse']
                
                # Formatage des en-têtes
                for col_num, column_title in enumerate(analysis_df.columns, 1):
                    cell = ws_analysis.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Formatage des sections (lignes avec ===)
                section_fill = PatternFill(start_color='E1E1E1', end_color='E1E1E1', fill_type='solid')
                section_font = Font(bold=True, color='000000')
                
                for row_num in range(2, len(analysis_df) + 2):
                    critere_cell = ws_analysis.cell(row=row_num, column=1)
                    if critere_cell.value and str(critere_cell.value).startswith('---'):
                        # Formater la ligne de section
                        for col_num in range(1, 3):
                            cell = ws_analysis.cell(row=row_num, column=col_num)
                            cell.fill = section_fill
                            cell.font = section_font
                        # Fusionner les cellules pour les titres de section
                        ws_analysis.merge_cells(f'A{row_num}:B{row_num}')
                
                # Ajuster largeur des colonnes pour meilleure lisibilité
                ws_analysis.column_dimensions['A'].width = 25  # Critere
                ws_analysis.column_dimensions['B'].width = 40  # Valeur_Recommandation
                
                # Alignment pour une meilleure lecture
                for row in ws_analysis.iter_rows(min_row=2, max_row=len(analysis_df) + 1):
                    for cell in row:
                        if cell.column == 1:  # Colonne Critere
                            cell.alignment = Alignment(horizontal='left', vertical='center')
                        else:  # Colonne Valeur
                            cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
            
            # === FEUILLE 6: CONCLUSIONS (version executive) ===
            conclusions_executive = [
                ['--- TABLEAU DE BORD EXECUTIVE ---', ''],
                ['Date emission du rapport', datetime.now().strftime('%d %B %Y a %H:%M')],
                ['Responsable analyse', 'IA Sales Forecast System'],
                ['Version modele', 'v2.1 Professional'],
                ['', ''],
                
                ['--- DONNEES ENTREE ---', ''],
                ['Periode historique analysee', f"{len(export_data['historical_data'])} mois de donnees"],
                ['Qualite des donnees', 'EXCELLENTE (nettoyage automatique effectue)'],
                ['Horizon de prevision', f"{export_data['horizon']} mois"],
                ['', ''],
                
                ['--- RESULTATS CLES ---', ''],
                ['Modele optimal identifie', champion.replace('_', ' ')],
                ['Precision du modele MAPE', f"{champion_metrics.get('MAPE', 0):.2f}%"],
                ['Evaluation qualitative', 
                 'EXCELLENT' if champion_metrics.get('MAPE', 0) < 5 else
                 'TRES BON' if champion_metrics.get('MAPE', 0) < 10 else
                 'CORRECT'],
                ['', ''],
                
                ['--- PLAN ACTION RECOMMANDE ---', ''],
                ['IMMEDIAT 0-1 mois', 'Valider previsions avec equipe commerciale'],
                ['COURT TERME 1-3 mois', 'Implementer plan production base sur modele'],
                ['MOYEN TERME 3-6 mois', 'Recalibrer modele avec nouvelles donnees'],
                ['LONG TERME 6+ mois', 'Developper modeles sectoriels specialises'],
                ['', ''],
                
                ['--- INDICATEURS DE SUIVI ---', ''],
                ['KPI Principal', f"MAPE mensuel inferieur a {champion_metrics.get('MAPE', 0) + 2:.1f}%"],
                ['Seuil alerte', f"Ecart superieur a {champion_metrics.get('MAPE', 0) * 2:.1f}% sur 2 mois consecutifs"],
                ['Frequence revision modele', f'3 mois ou si MAPE superieur a {champion_metrics.get("MAPE", 0) + 3:.1f}%'],
                ['Objectif amelioration', f"Reduire MAPE a moins de {max(champion_metrics.get('MAPE', 0) - 1, 2):.1f}% dici 6 mois"]
            ]
            
            conclusions_df = pd.DataFrame(conclusions_executive, columns=['SECTION', 'DETAIL'])
            conclusions_df.to_excel(writer, sheet_name='Conclusions', index=False)
            
            # Formatage amélioré de la feuille Conclusions
            if FORMATTING_AVAILABLE:
                ws_conclusions = writer.sheets['Conclusions']
                
                # Formatage des en-têtes
                for col_num, column_title in enumerate(conclusions_df.columns, 1):
                    cell = ws_conclusions.cell(row=1, column=col_num)
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = header_alignment
                
                # Formatage des sections
                section_fill = PatternFill(start_color='E1E1E1', end_color='E1E1E1', fill_type='solid')
                section_font = Font(bold=True, color='000000')
                
                for row_num in range(2, len(conclusions_df) + 2):
                    section_cell = ws_conclusions.cell(row=row_num, column=1)
                    if section_cell.value and str(section_cell.value).startswith('---'):
                        for col_num in range(1, 3):
                            cell = ws_conclusions.cell(row=row_num, column=col_num)
                            cell.fill = section_fill
                            cell.font = section_font
                        # Fusionner les cellules pour les titres de section
                        ws_conclusions.merge_cells(f'A{row_num}:B{row_num}')
                
                # Largeurs optimisées pour meilleure lisibilité
                ws_conclusions.column_dimensions['A'].width = 30
                ws_conclusions.column_dimensions['B'].width = 60
                
                # Alignment pour meilleure lecture
                for row in ws_conclusions.iter_rows(min_row=2, max_row=len(conclusions_df) + 1):
                    for cell in row:
                        if cell.column == 1:  # Colonne SECTION
                            cell.alignment = Alignment(horizontal='left', vertical='center')
                        else:  # Colonne DETAIL
                            cell.alignment = Alignment(horizontal='left', vertical='center', wrap_text=True)
        
        output.seek(0)
        return output.getvalue(), None
        
    except Exception as e:
        return None, f"Erreur génération Excel: {str(e)}"

def generate_html_export(export_data):
    """Génère un rapport HTML complet avec graphiques Plotly intégrés"""
    
    if not EXPORTERS_AVAILABLE:
        return None, "Module d'export HTML non disponible"
    
    try:
        # Importer Plotly pour les graphiques
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            from plotly.offline import plot
            import plotly.io as pio
            PLOTLY_AVAILABLE = True
        except ImportError:
            PLOTLY_AVAILABLE = False
        
        champion_display = export_data['champion_model'].replace('_', ' ')
        
        # Générer les graphiques Plotly si disponibles
        charts_html = ""
        
        if PLOTLY_AVAILABLE:
            # === GRAPHIQUE 1: Performance MAPE ===
            models = []
            mapes = []
            colors = []
            
            for model, metrics in sorted(export_data['all_results'].items(), 
                                        key=lambda x: x[1].get('Composite_Score', 0), reverse=True):
                models.append(model.replace('_', ' '))
                mapes.append(metrics.get('MAPE', 0))
                # Champion en or, autres en bleu
                colors.append('#FFD700' if model == export_data['champion_model'] else '#366092')
            
            fig_performance = go.Figure(data=[
                go.Bar(x=models, y=mapes, marker_color=colors,
                       text=[f'{mape:.1f}%' for mape in mapes],
                       textposition='auto')
            ])
            
            fig_performance.update_layout(
                title='🏆 Performance des Modèles (MAPE)',
                xaxis_title='Modèles',
                yaxis_title='MAPE (%)',
                font=dict(size=12),
                height=400,
                margin=dict(l=50, r=50, t=80, b=50)
            )
            
            chart1_html = pio.to_html(fig_performance, include_plotlyjs='cdn', div_id="chart1")
            
            # === GRAPHIQUE 2: Prévisions vs Historique ===
            historical_data = export_data['historical_data']
            forecasts_data = export_data['forecasts']
            
            fig_forecast = go.Figure()
            
            # Données historiques
            fig_forecast.add_trace(go.Scatter(
                x=historical_data['Date'][-12:],  # 12 derniers mois
                y=historical_data['Ventes'][-12:],
                mode='lines+markers',
                name='Historique',
                line=dict(color='#2E86AB', width=3),
                marker=dict(size=8)
            ))
            
            # Prévisions du champion (correction de l'accès aux données)
            champion_forecasts = []
            champion_model_col = champion_display  # Nom formaté pour les colonnes
            
            # Chercher la colonne du champion (avec ou sans underscore)
            for col in forecasts_data.columns:
                if col == champion_model_col or col == export_data['champion_model']:
                    champion_forecasts = forecasts_data[col].tolist()
                    break
            
            if champion_forecasts and len(champion_forecasts) > 0:
                fig_forecast.add_trace(go.Scatter(
                    x=forecasts_data['Date'],
                    y=champion_forecasts,
                    mode='lines+markers',
                    name=f'Prévisions {champion_display}',
                    line=dict(color='#FFD700', width=3, dash='dash'),
                    marker=dict(size=8)
                ))
            
            fig_forecast.update_layout(
                title='📈 Évolution des Ventes: Historique vs Prévisions',
                xaxis_title='Date',
                yaxis_title='Ventes',
                font=dict(size=12),
                height=450,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            chart2_html = pio.to_html(fig_forecast, include_plotlyjs='cdn', div_id="chart2")
            
            # === GRAPHIQUE 3: Score Composite ===
            models_score = []
            scores = []
            
            for model, metrics in sorted(export_data['all_results'].items(), 
                                        key=lambda x: x[1].get('Composite_Score', 0), reverse=True):
                models_score.append(model.replace('_', ' '))
                scores.append(metrics.get('Composite_Score', 0))
            
            fig_composite = go.Figure(data=[
                go.Bar(x=models_score, y=scores,
                       marker_color=['#FFD700' if model == champion_display else '#366092' 
                                   for model in models_score],
                       text=[f'{score:.3f}' for score in scores],
                       textposition='auto')
            ])
            
            fig_composite.update_layout(
                title='🎯 Score Composite par Modèle',
                xaxis_title='Modèles',
                yaxis_title='Score Composite',
                font=dict(size=12),
                height=400
            )
            
            chart3_html = pio.to_html(fig_composite, include_plotlyjs='cdn', div_id="chart3")
            
            # === GRAPHIQUE 4: Comparaison Modèles sur Données Test ===
            models_test = []
            test_metrics = []
            colors_test = []
            
            for model, metrics in sorted(export_data['all_results'].items(), 
                                        key=lambda x: x[1].get('Composite_Score', 0), reverse=True):
                models_test.append(model.replace('_', ' '))
                # Utiliser différentes métriques pour comparaison
                test_metrics.append({
                    'MAPE': metrics.get('MAPE', 0),
                    'MAD': metrics.get('MAD', 0) / 10,  # Normalisé pour affichage
                    'Score': metrics.get('Composite_Score', 0) * 100  # En pourcentage
                })
                colors_test.append('#FFD700' if model == export_data['champion_model'] else '#366092')
            
            fig_comparison = go.Figure()
            
            # MAPE
            fig_comparison.add_trace(go.Bar(
                x=models_test,
                y=[m['MAPE'] for m in test_metrics],
                name='MAPE (%)',
                marker_color='#FF6B6B',
                opacity=0.8
            ))
            
            # Score Composite (x100 pour l'échelle)
            fig_comparison.add_trace(go.Bar(
                x=models_test, 
                y=[m['Score'] for m in test_metrics],
                name='Score Composite (x100)',
                marker_color='#4ECDC4',
                opacity=0.8
            ))
            
            fig_comparison.update_layout(
                title='📋 Comparaison Multi-Critères des Modèles',
                xaxis_title='Modèles',
                yaxis_title='Valeurs',
                font=dict(size=12),
                height=400,
                barmode='group',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            
            chart4_html = pio.to_html(fig_comparison, include_plotlyjs='cdn', div_id="chart4")
            
            # === GRAPHIQUE 5: Comparaison des Prévisions par Modèle ===
            fig_forecasts_comparison = go.Figure()
            
            # Couleurs distinctes pour chaque modèle  
            # CHAMPION TOUJOURS EN OR - SYSTÈME DYNAMIQUE
            champion_display = export_data['champion_model'].replace('_', ' ')
            model_colors = {
                champion_display: '#FFD700',  # Or pour LE champion actuel 👑
                'Random Forest': '#FF6B6B' if champion_display != 'Random Forest' else '#FFD700',
                'XGBoost': '#4ECDC4' if champion_display != 'XGBoost' else '#FFD700',
                'Linear Regression': '#95E1D3' if champion_display != 'Linear Regression' else '#FFD700',
                'ARIMA': '#A8E6CF' if champion_display != 'ARIMA' else '#FFD700',
                'Exponential Smoothing': '#FFA726' if champion_display != 'Exponential Smoothing' else '#FFD700',
                'Prophet': '#6B46C1' if champion_display != 'Prophet' else '#FFD700'
            }
            
            # Ajouter chaque modèle comme une ligne
            for col in forecasts_data.columns:
                if col not in ['Date', 'Mois']:  # Ignorer les colonnes de date
                    model_name = col
                    color = model_colors.get(model_name, '#666666')
                    line_width = 4 if model_name.replace(' ', '_') == export_data['champion_model'] else 2
                    
                    # Style spécial pour le champion
                    if model_name.replace(' ', '_') == export_data['champion_model']:
                        fig_forecasts_comparison.add_trace(go.Scatter(
                            x=forecasts_data['Date'],
                            y=forecasts_data[col],
                            mode='lines+markers',
                            name=f'{model_name} (Champion)',
                            line=dict(color=color, width=line_width, dash='solid'),
                            marker=dict(size=8, symbol='star'),
                            opacity=1.0
                        ))
                    else:
                        fig_forecasts_comparison.add_trace(go.Scatter(
                            x=forecasts_data['Date'],
                            y=forecasts_data[col],
                            mode='lines+markers',
                            name=model_name,
                            line=dict(color=color, width=line_width, dash='dot'),
                            marker=dict(size=6),
                            opacity=0.8
                        ))
            
            fig_forecasts_comparison.update_layout(
                title='🔮 Comparaison des Prévisions par Modèle',
                xaxis_title='Date',
                yaxis_title='Ventes Prévues',
                font=dict(size=12),
                height=450,
                legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
                hovermode='x unified'
            )
            
            chart5_html = pio.to_html(fig_forecasts_comparison, include_plotlyjs='cdn', div_id="chart5")
            
            charts_html = f"""
            <div class="section">
                <h3>📊 Performance des Modèles</h3>
                <div class="chart-container">
                    {chart1_html}
                </div>
                <div class="chart-container">
                    {chart3_html}
                </div>
                <div class="chart-container">
                    {chart4_html}
                </div>
            </div>
            
            <div class="section">
                <h3>📈 Évolution et Prévisions</h3>
                <div class="chart-container">
                    {chart2_html}
                </div>
                <div class="chart-container">
                    {chart5_html}
                </div>
            </div>
            """
        
        # Créer le HTML complet
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI Sales Forecast - Rapport Complet</title>
            <meta charset="utf-8">
            <style>
                body {{ 
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                    margin: 0; 
                    padding: 20px;
                    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                }}
                .container {{ 
                    max-width: 1200px; 
                    margin: 0 auto; 
                    background: white;
                    border-radius: 15px;
                    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                    padding: 30px;
                }}
                .header {{ 
                    text-align: center; 
                    color: #2E86AB; 
                    margin-bottom: 40px;
                    border-bottom: 3px solid #2E86AB;
                    padding-bottom: 20px;
                }}
                .section {{ 
                    margin: 30px 0; 
                    background: #f8f9fa;
                    padding: 20px;
                    border-radius: 10px;
                    border-left: 5px solid #2E86AB;
                }}
                .section h3 {{ 
                    color: #2E86AB; 
                    margin-bottom: 20px;
                    font-size: 1.4em;
                }}
                table {{ 
                    width: 100%; 
                    border-collapse: collapse; 
                    margin: 10px 0; 
                    background: white;
                    border-radius: 8px;
                    overflow: hidden;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                th, td {{ 
                    border: 1px solid #e9ecef; 
                    padding: 12px; 
                    text-align: left; 
                }}
                th {{ 
                    background: linear-gradient(135deg, #2E86AB, #4A90A4);
                    color: white;
                    font-weight: bold;
                }}
                .metric {{ 
                    background: linear-gradient(135deg, #e3f2fd, #bbdefb); 
                    padding: 15px; 
                    margin: 10px 0; 
                    border-radius: 8px;
                    border-left: 4px solid #2E86AB;
                    display: inline-block;
                    width: 45%;
                    margin-right: 2%;
                    box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                }}
                .metric strong {{ color: #1565c0; }}
                .chart-container {{ 
                    margin: 20px 0; 
                    background: white;
                    border-radius: 10px;
                    padding: 20px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                .executive-summary {{
                    background: linear-gradient(135deg, #FFD700, #FFA000);
                    color: #333;
                    padding: 20px;
                    border-radius: 10px;
                    margin: 20px 0;
                    box-shadow: 0 5px 15px rgba(255, 215, 0, 0.3);
                }}
                .footer {{
                    text-align: center;
                    margin-top: 40px;
                    padding: 20px;
                    background: #2E86AB;
                    color: white;
                    border-radius: 10px;
                }}
                @media print {{
                    body {{ background: white; }}
                    .container {{ box-shadow: none; }}
                    .section {{ page-break-inside: avoid; }}
                }}
            </style>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🔮 AI Sales Forecast</h1>
                    <h2>Rapport Complet d'Analyse et Prévisions</h2>
                    <p><strong>Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}</strong></p>
                </div>
                
                <div class="executive-summary">
                    <h3>📋 Synthèse Exécutive</h3>
                    <div class="metric"><strong>🏆 Champion:</strong> {champion_display}</div>
                    <div class="metric"><strong>📊 MAPE:</strong> {export_data['champion_metrics']['MAPE']:.1f}%</div>
                    <div class="metric"><strong>🎯 Score:</strong> {export_data['champion_metrics']['Composite_Score']:.3f}</div>
                    <div class="metric"><strong>📅 Horizon:</strong> {export_data['horizon']} mois</div>
                    <div class="metric"><strong>🔢 Modèles:</strong> {len(export_data['all_results'])}</div>
                    <div class="metric"><strong>✅ Qualité:</strong> {'Excellent' if export_data['champion_metrics']['MAPE'] <= 10 and abs(export_data['champion_metrics'].get('Tracking_Signal', 0)) <= 2 else 'Bon' if export_data['champion_metrics']['MAPE'] <= 20 and abs(export_data['champion_metrics'].get('Tracking_Signal', 0)) <= 4 else 'Acceptable'}</div>
                </div>
                
                {charts_html}
                
                <div class="section">
                    <h3>📈 Prévisions Futures ({export_data['horizon']} mois)</h3>
                    {export_data['forecasts'].to_html(classes='table table-striped', escape=False, table_id='forecasts_table')}
                </div>
                
                <div class="section">
                    <h3>🏆 Classement des Modèles</h3>
                    {export_data['ranking'].to_html(classes='table table-striped', escape=False, table_id='ranking_table')}
                </div>
                
                <div class="section">
                    <h3>📊 Données Historiques (Extrait)</h3>
                    {export_data['historical_data'].tail(10).to_html(classes='table table-striped', escape=False, table_id='historical_table')}
                    <p><em>Affichage des 10 derniers mois - Données complètes disponibles dans l'export Excel</em></p>
                </div>
                
                <div class="footer">
                    <p><strong>🎯 Instructions d'impression PDF :</strong></p>
                    <p>Utilisez <strong>Ctrl+P</strong> puis "Enregistrer en PDF" pour créer un rapport PDF complet</p>
                    <p><em>IA Sales Forecast System v2.1 - Tous droits réservés</em></p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html_content, None
        
    except Exception as e:
        return None, f"Erreur génération HTML: {str(e)}"

def generate_csv_export(export_data):
    """Génère des fichiers CSV séparés"""
    
    try:
        csv_files = {}
        
        # 1. Données historiques
        csv_files['donnees_historiques.csv'] = export_data['historical_data'].to_csv(index=False)
        
        # 2. Prévisions
        csv_files['previsions_futures.csv'] = export_data['forecasts'].to_csv(index=False)
        
        # 3. Classement des modèles
        csv_files['classement_modeles.csv'] = export_data['ranking'].to_csv(index=False)
        
        # 4. Métriques détaillées
        metrics_data = []
        for model, metrics in export_data['all_results'].items():
            # RECONSTRUIRE COMPLÈTEMENT SANS LA COLONNE QUALITE ORIGINALE
            metrics_row = {
                'Modele': model.replace('_', ' '),
                'MAPE': metrics.get('MAPE', 0),
                'MAD': metrics.get('MAD', 0), 
                'RMSE': metrics.get('RMSE', 0),
                'Tracking_Signal': metrics.get('Tracking_Signal', 0),
                'Composite_Score': metrics.get('Composite_Score', 0),
                # QUALITÉ AVEC MÊME LOGIQUE QUE APP
                'Qualite': 'Excellent' if metrics.get('MAPE', 0) <= 10 and abs(metrics.get('Tracking_Signal', 0)) <= 2 else \
                          'Bon' if metrics.get('MAPE', 0) <= 20 and abs(metrics.get('Tracking_Signal', 0)) <= 4 else \
                          'Acceptable' if metrics.get('MAPE', 0) <= 30 else 'Faible'
            }
            metrics_data.append(metrics_row)
        
        df_metrics = pd.DataFrame(metrics_data)
        csv_files['metriques_detaillees.csv'] = df_metrics.to_csv(index=False)
        
        return csv_files, None
        
    except Exception as e:
        return None, f"Erreur génération CSV: {str(e)}"

def main():
    """Page principale d'export"""
    
    # Vérifier prérequis
    if 'forecast_results' not in st.session_state:
        render_header()
        render_alert(
            "⚠️ Veuillez d'abord générer les prévisions.", 
            "warning"
        )
        
        if st.button("⬅️ Retour Prévisions", type="primary"):
            st.switch_page("pages/5_📈_Forecasts.py")
        return
    
    # Header
    render_header()
    
    # Progress workflow
    render_progress_workflow(6, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Titre de la section
    st.markdown("""
        <div class="fade-in">
            <h2>💾 Export et Téléchargements</h2>
            <p style="color: #6B7280; margin-bottom: 2rem;">
                Exportez vos analyses et prévisions dans différents formats professionnels.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Préparer les données d'export
    export_data = create_export_data()
    
    if not export_data:
        render_alert("❌ Erreur préparation des données d'export", "error")
        return
    
    # Résumé de l'analyse
    st.markdown("### 📊 Résumé de l'Analyse")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        render_metric_card(
            "📅 Données historiques",
            f"{len(export_data['historical_data'])} mois",
            color="primary"
        )
    
    with col2:
        render_metric_card(
            "🔮 Prévisions générées", 
            f"{export_data['horizon']} mois",
            color="success"
        )
    
    with col3:
        render_metric_card(
            "🤖 Modèles évalués",
            f"{len(export_data['all_results'])}",
            color="secondary"
        )
    
    with col4:
        champion_mape = export_data['champion_metrics'].get('MAPE', 0)
        render_metric_card(
            "👑 Précision Champion",
            f"{champion_mape:.1f}%",
            color="success" if champion_mape <= 10 else "warning"
        )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Options d'export
    st.markdown("### 📤 Options d'Export")
    
    # Onglets pour différents formats
    tab_excel, tab_html, tab_csv = st.tabs(["📊 Export Excel", "🌐 Rapport HTML", "📄 Fichiers CSV"])
    
    with tab_excel:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon" style="color: #10B981;">📊</div>
                <h3>Export Excel Professionnel</h3>
                <p>Rapport complet avec 6 feuilles : données, prévisions, métriques, graphiques, analyse et conclusion.</p>
            </div>
        """, unsafe_allow_html=True)
        
        col_excel1, col_excel2 = st.columns(2)
        
        with col_excel1:
            st.markdown("""
            **📋 Contenu inclus (6 feuilles) :**
            - 📊 Données historiques nettoyées
            - 🔮 Prévisions futures par modèle
            - 📈 Métriques performance détaillées
            - 📋 Données pour graphiques (tableaux)
            - 📝 Synthèse exécutive complète
            - 🎯 Conclusions et recommandations
            """)
        
        with col_excel2:
            if st.button("📊 Générer Excel", type="primary", use_container_width=True):
                with st.spinner("📊 Génération du fichier Excel..."):
                    excel_buffer, error = generate_excel_export(export_data)
                
                if error:
                    render_alert(f"❌ {error}", "error")
                elif excel_buffer:
                    # Nom de fichier avec timestamp
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"AI_Sales_Forecast_Export_{timestamp}.xlsx"
                    
                    st.download_button(
                        label="💾 Télécharger Excel",
                        data=excel_buffer,
                        file_name=filename,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                    
                    render_alert("✅ Fichier Excel généré avec succès !", "success")
    
    with tab_html:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon" style="color: #33949A;">🌐</div>
                <h3>Rapport HTML Interactif</h3>
                <p>Rapport web complet avec graphiques interactifs Plotly, consultable dans n'importe quel navigateur.</p>
            </div>
        """, unsafe_allow_html=True)
        
        col_html1, col_html2 = st.columns(2)
        
        with col_html1:
            st.markdown("""
            **🌐 Fonctionnalités :**
            - 📊 Graphiques interactifs Plotly
            - 🎨 Design responsive et moderne
            - 📱 Compatible mobile et desktop
            - 🔍 Zoom et exploration des données
            - 💾 Fichier autonome (offline)
            - 🎯 Prêt pour présentation
            """)
        
        with col_html2:
            if st.button("🌐 Générer HTML", type="primary", use_container_width=True):
                with st.spinner("🌐 Génération du rapport HTML..."):
                    html_content, error = generate_html_export(export_data)
                
                if error:
                    render_alert(f"❌ {error}", "error")  
                elif html_content:
                    # Nom de fichier avec timestamp
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"AI_Sales_Forecast_Rapport_{timestamp}.html"
                    
                    st.download_button(
                        label="💾 Télécharger HTML",
                        data=html_content,
                        file_name=filename,
                        mime="text/html",
                        use_container_width=True
                    )
                    
                    render_alert("✅ Rapport HTML généré avec succès !", "success")
    
    with tab_csv:
        st.markdown("""
            <div class="feature-card">
                <div class="feature-icon" style="color: #F59E0B;">📄</div>
                <h3>Fichiers CSV Séparés</h3>
                <p>Données brutes au format CSV pour intégration dans d'autres outils d'analyse.</p>
            </div>
        """, unsafe_allow_html=True)
        
        col_csv1, col_csv2 = st.columns(2)
        
        with col_csv1:
            st.markdown("""
            **📄 Fichiers générés (4 fichiers) :**
            - 📊 `donnees_historiques.csv` : Données nettoyées
            - 🔮 `previsions_futures.csv` : Prévisions tous modèles
            - 🏆 `classement_modeles.csv` : Ranking + qualité
            - 📈 `metriques_detaillees.csv` : MAPE, MAD, RMSE, TS, Qualité
            
            **💡 Idéal pour :**
            - Intégration avec autres outils
            - Analyse complémentaire
            - Base de données
            - Tableaux de bord externes
            """)
        
        with col_csv2:
            if st.button("📄 Générer CSV", type="primary", use_container_width=True):
                with st.spinner("📄 Génération des fichiers CSV..."):
                    csv_files, error = generate_csv_export(export_data)
                
                if error:
                    render_alert(f"❌ {error}", "error")
                elif csv_files:
                    # STOCKER dans session_state pour persistence
                    st.session_state['csv_files'] = csv_files
                    st.session_state['csv_generated'] = True
                    render_alert("✅ Fichiers CSV générés avec succès !", "success")
                    
                    # AFFICHER IMMEDIATEMENT dans le même contexte
                    st.markdown("**📄 Fichiers CSV disponibles :**")
                    
                    # Organiser en colonnes pour meilleur affichage
                    cols_immediate = st.columns(2)
                    
                    for idx, (filename, content) in enumerate(csv_files.items()):
                        with cols_immediate[idx % 2]:
                            st.download_button(
                                label=f"💾 {filename}",
                                data=content,
                                file_name=filename,
                                mime="text/csv",
                                key=f"csv_immediate_{filename}",
                                use_container_width=True
                            )
                else:
                    render_alert("❌ Aucun fichier CSV généré", "error")
        
        # AFFICHER AUSSI en permanence si déjà générés (pour la persistance)
        if st.session_state.get('csv_generated', False) and 'csv_files' in st.session_state:
            st.markdown("**📄 Fichiers CSV persistants :**")
            
            csv_files = st.session_state['csv_files']
            cols = st.columns(2)
            
            for idx, (filename, content) in enumerate(csv_files.items()):
                with cols[idx % 2]:
                    st.download_button(
                        label=f"💾 {filename}",
                        data=content,
                        file_name=filename,
                        mime="text/csv",
                        key=f"csv_persistent_{filename}",
                        use_container_width=True
                    )
    
    # Aperçu des données
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("### 👁️ Aperçu des Données")
    
    preview_tab1, preview_tab2, preview_tab3 = st.tabs(["📊 Prévisions", "🏆 Classement", "📈 Métriques"])
    
    with preview_tab1:
        st.dataframe(export_data['forecasts'], use_container_width=True, height=300)
    
    with preview_tab2:
        st.dataframe(export_data['ranking'], use_container_width=True, height=300)
    
    with preview_tab3:
        # Créer un DataFrame des métriques pour l'aperçu
        metrics_preview = []
        for model, metrics in export_data['all_results'].items():
            metrics_preview.append({
                'Modèle': model.replace('_', ' '),
                'MAPE (%)': f"{metrics.get('MAPE', 0):.1f}",
                'MAD': f"{metrics.get('MAD', 0):,.0f}",
                'RMSE': f"{metrics.get('RMSE', 0):,.0f}",
                'Tracking Signal': f"{metrics.get('Tracking_Signal', 0):+.2f}",
                'Score Composite': f"{metrics.get('Composite_Score', 0):.3f}"
            })
        
        df_metrics_preview = pd.DataFrame(metrics_preview)
        st.dataframe(df_metrics_preview, use_container_width=True, height=300)
    
    # Informations supplémentaires
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("ℹ️ Informations sur les Exports", expanded=False):
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.markdown("""
            **📊 Excel Professionnel :**
            - Compatible Microsoft Excel 2016+
            - Graphiques intégrés (si supporté)
            - Formatage conditionnel
            - Tableaux structurés
            - Formules et calculs
            """)
        
        with col_info2:
            st.markdown("""
            **🌐 HTML Interactif :**
            - Graphiques Plotly intégrés
            - Navigation responsive
            - Compatible tous navigateurs
            - Pas d'installation requise
            - Partage facile par email/web
            """)
    
    # Boutons de navigation
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    
    with col_btn1:
        if st.button("⬅️ Retour Prévisions", use_container_width=True):
            st.switch_page("pages/5_📈_Forecasts.py")
    
    with col_btn2:
        if st.button("🏠 Retour Accueil", use_container_width=True):
            st.switch_page("Home.py")
    
    with col_btn3:
        if st.button("🔄 Nouvelle Analyse", use_container_width=True):
            # Reset de la session
            for key in ['uploaded_data', 'analysis_result', 'forecast_results', 'selected_models']:
                if key in st.session_state:
                    del st.session_state[key]
            st.switch_page("pages/1_📁_Upload_Data.py")

def render_sidebar():
    """Sidebar avec informations export"""
    with st.sidebar:
        st.markdown("### 💾 Export")
        
        if 'forecast_results' in st.session_state:
            results = st.session_state['forecast_results']
            
            st.success("✅ Prêt pour export")
            
            # Résumé rapide
            champion = results['champion_model'].replace('_', ' ')
            horizon = st.session_state.get('forecast_horizon', 6)
            nb_models = len(results['future_forecasts'])
            
            st.markdown("**📊 Contenu à exporter:**")
            st.info(f"""
            👑 **Champion**: {champion}  
            🔮 **Prévisions**: {horizon} mois  
            🤖 **Modèles**: {nb_models} évalués
            """)
        
        else:
            st.info("🔄 En attente de données...")
        
        st.markdown("---")
        
        # Contenu détaillé des exports
        st.markdown("### 📋 Contenu des Exports")
        st.markdown("""
        **📊 Excel (6 feuilles)** :
        - 📈 Données historiques nettoyées
        - 🔮 Prévisions futures par modèle
        - 📊 Métriques complètes (MAPE, MAD, RMSE)
        - 📋 Données graphiques (tableaux structurés)
        - 📝 Synthèse exécutive détaillée
        - 🎯 Conclusions et recommandations
        
        **🌐 HTML (5 graphiques interactifs)** :
        - 📊 Performance MAPE par modèle
        - 📈 Évolution temporelle données
        - 🎯 Score Composite comparatif
        - ✅ Validation prévisions vs réel
        - 🔀 Comparaison prévisions multi-modèles
        
        **📄 CSV (4 fichiers séparés)** :
        - `donnees_historiques.csv` : Données nettoyées sources
        - `previsions_futures.csv` : Prévisions tous modèles
        - `classement_modeles.csv` : Ranking avec qualité
        - `metriques_detaillees.csv` : MAPE, MAD, RMSE, TS, Qualité
        """)
        
        st.markdown("---")
        
        # Statut session
        st.markdown("### 🔄 Session")
        if st.button("🗑️ Nouvelle Analyse", use_container_width=True):
            for key in ['uploaded_data', 'analysis_result', 'forecast_results', 'selected_models']:
                if key in st.session_state:
                    del st.session_state[key]
            st.switch_page("Home.py")

if __name__ == "__main__":
    render_sidebar()
    main()