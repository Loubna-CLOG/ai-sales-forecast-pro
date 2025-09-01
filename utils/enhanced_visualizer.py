"""
Enhanced Visualizer - Graphiques complets pour l'application
Historique, prévisions, comparaisons, feature importance, analyse saisonnière
Phase B Extension: Graphiques avancés pour interface professionnelle
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime

class EnhancedVisualizer:
    def __init__(self, print_optimized=False):
        self.colors = {
            'historical': '#2E86C1',
            'xgboost': '#E74C3C', 
            'random_forest': '#27AE60',
            'linear_regression': '#9B59B6',
            'arima': '#F39C12',
            'exponential_smoothing': '#E67E22',
            'moving_average': '#8E44AD',
            'validation_split': '#BDC3C7'
        }
        
        # Configuration pour impression PDF optimisée - PAGINATION CONTRÔLÉE
        if print_optimized:
            self.chart_config = {
                'width': 1100,    # Largeur optimisée pour 25cm landscape max
                'height': 420,    # Hauteur réduite pour éviter pages vides (14cm max)
                'font_size': 10,  # Police plus petite pour plus de contenu
                'title_size': 14, # Titre compact
                'margin': {'l': 40, 'r': 40, 't': 60, 'b': 40}  # Marges minimales
            }
        else:
            self.chart_config = {
                'width': 800,
                'height': 400, 
                'font_size': 14,
                'title_size': 20,
                'margin': {'l': 80, 'r': 80, 't': 100, 'b': 80}
            }
        
    def create_historical_chart(self, df, title="Historique des Ventes"):
        """Graphique historique des ventes"""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['Date'],
            y=df['Ventes'],
            mode='lines+markers',
            name='Ventes Historiques',
            line=dict(color=self.colors['historical'], width=3),
            marker=dict(size=6),
            hovertemplate='<b>%{x}</b><br>Ventes: %{y:,.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            title={
                'text': f'📈 {title}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': self.chart_config['title_size'], 'color': '#2C3E50'}
            },
            xaxis_title='Date',
            yaxis_title='Ventes (unités)',
            hovermode='x unified',
            showlegend=True,
            width=self.chart_config['width'],
            height=self.chart_config['height'],
            margin=self.chart_config['margin'],
            font={'size': self.chart_config['font_size']},
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        # Style des axes
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        
        return fig
    
    def create_forecast_comparison_chart(self, df, all_forecasts, test_data, title="Comparaison des Prévisions"):
        """Graphique comparatif des prévisions de tous les modèles"""
        fig = go.Figure()
        
        # Données historiques complètes
        fig.add_trace(go.Scatter(
            x=df['Date'],
            y=df['Ventes'],
            mode='lines',
            name='Historique',
            line=dict(color=self.colors['historical'], width=3),
            hovertemplate='<b>%{x}</b><br>Ventes: %{y:,.0f}<extra></extra>'
        ))
        
        # Ligne de séparation train/test (simplifiée pour éviter erreurs Plotly)
        # split_date = test_data['Date'].min()
        # fig.add_vline(x=split_date, line_dash="dash", line_color="#BDC3C7")
        
        # Prévisions de chaque modèle
        test_dates = test_data['Date'].values
        model_colors = {
            'XGBoost': self.colors['xgboost'],
            'Random_Forest': self.colors['random_forest'],
            'Linear_Regression': self.colors['linear_regression'],
            'ARIMA': self.colors['arima'],
            'Exponential_Smoothing': self.colors['exponential_smoothing'],
            'Moving_Average': self.colors['moving_average']
        }
        
        for model_name, result in all_forecasts.items():
            if result['status'] == 'success' and len(result['forecast']) == len(test_dates):
                color = model_colors.get(model_name, '#34495E')
                width = 4 if model_name == 'XGBoost' else 2
                dash = 'solid' if model_name in ['XGBoost', 'Random_Forest'] else 'dot'
                
                fig.add_trace(go.Scatter(
                    x=test_dates,
                    y=result['forecast'],
                    mode='lines+markers',
                    name=f'Prévision {model_name}',
                    line=dict(color=color, width=width, dash=dash),
                    marker=dict(size=6),
                    hovertemplate=f'<b>{model_name}</b><br>%{{x}}<br>Prévision: %{{y:,.0f}}<extra></extra>'
                ))
        
        fig.update_layout(
            title={
                'text': f'📊 {title}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'color': '#2C3E50'}
            },
            xaxis_title='Date',
            yaxis_title='Ventes (unités)',
            hovermode='x unified',
            height=500,
            showlegend=True,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        # Style
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        
        return fig
    
    def create_future_forecasts_chart(self, df, future_forecasts, horizon=6, title="Prévisions Futures"):
        """Graphique des prévisions futures"""
        fig = go.Figure()
        
        # Historique récent (12 derniers mois)
        recent_data = df.tail(12)
        fig.add_trace(go.Scatter(
            x=recent_data['Date'],
            y=recent_data['Ventes'],
            mode='lines+markers',
            name='Historique Récent',
            line=dict(color=self.colors['historical'], width=3),
            marker=dict(size=8),
            hovertemplate='<b>Historique</b><br>%{x}<br>Ventes: %{y:,.0f}<extra></extra>'
        ))
        
        # Prévisions futures pour les modèles principaux
        last_date = df['Date'].max()
        # Créer les dates futures manuellement pour éviter l'erreur DateOffset
        future_dates = []
        for i in range(horizon):
            months_to_add = i + 1
            new_month = last_date.month + months_to_add
            new_year = last_date.year + ((new_month - 1) // 12)
            new_month = ((new_month - 1) % 12) + 1
            future_dates.append(pd.Timestamp(year=new_year, month=new_month, day=1))
        
        main_models = ['XGBoost', 'Random_Forest', 'Linear_Regression']
        model_colors = {
            'XGBoost': self.colors['xgboost'],
            'Random_Forest': self.colors['random_forest'], 
            'Linear_Regression': self.colors['linear_regression']
        }
        
        for model_name in main_models:
            if model_name in future_forecasts and future_forecasts[model_name]['status'] == 'success':
                forecasts = future_forecasts[model_name]['forecast'][:horizon]
                color = model_colors[model_name]
                width = 4 if model_name in ['XGBoost', 'Random_Forest'] else 3
                
                fig.add_trace(go.Scatter(
                    x=future_dates,
                    y=forecasts,
                    mode='lines+markers',
                    name=f'{model_name} 2025',
                    line=dict(color=color, width=width, dash='dot'),
                    marker=dict(size=10, symbol='diamond'),
                    hovertemplate=f'<b>{model_name}</b><br>%{{x}}<br>Prévision: %{{y:,.0f}}<extra></extra>'
                ))
        
        # Ligne de séparation présent/futur (simplifiée pour éviter erreurs Plotly)
        # fig.add_vline(x=df['Date'].max(), line_dash="dash", line_color="#E74C3C")
        
        fig.update_layout(
            title={
                'text': f'🔮 {title}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'color': '#2C3E50'}
            },
            xaxis_title='Date',
            yaxis_title='Ventes (unités)',
            hovermode='x unified',
            height=450,
            showlegend=True,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        
        return fig
    
    def create_xgboost_feature_importance_chart(self, feature_importance, title="XGBoost Feature Importance"):
        """Graphique feature importance XGBoost"""
        if not feature_importance:
            return None
        
        # Préparer les données
        features_df = pd.DataFrame([
            {'Feature': feature, 'Importance': importance}
            for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        ]).head(10)
        
        # Graphique
        fig = px.bar(
            features_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title=f'🧠 {title}',
            color='Importance',
            color_continuous_scale='viridis',
            height=400
        )
        
        # Style
        fig.update_layout(
            title={'x': 0.5, 'xanchor': 'center', 'font': {'size': 18, 'color': '#2C3E50'}},
            xaxis_title='Importance',
            yaxis_title='Features',
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False
        )
        
        # Ordre inversé pour que le plus important soit en haut
        fig.update_yaxes(categoryorder='total ascending')
        
        return fig
    
    def create_performance_comparison_chart(self, results_df, title="Performance des Modèles"):
        """Graphique comparaison des performances (MAPE)"""
        # Nettoyer les noms des modèles pour meilleure lisibilité
        results_df_clean = results_df.copy()
        model_names_clean = {
            'Random_Forest': 'Random Forest',
            'Linear_Regression': 'Linear Regression',
            'Exponential_Smoothing': 'Exponential Smoothing',
            'Moving_Average': 'Moving Average',
            'XGBoost': 'XGBoost',
            'ARIMA': 'ARIMA'
        }
        results_df_clean['Modele'] = results_df_clean['Modele'].map(model_names_clean).fillna(results_df_clean['Modele'])
        
        # Trier par MAPE croissant
        results_sorted = results_df_clean.sort_values('MAPE')
        
        # Couleurs selon la performance
        colors = ['#27AE60' if i == 0 else '#F39C12' if i == 1 else '#E74C3C' if i >= 4 else '#3498DB' 
                 for i in range(len(results_sorted))]
        
        fig = go.Figure(data=[
            go.Bar(
                x=results_sorted['MAPE'],
                y=results_sorted['Modele'],
                orientation='h',
                marker=dict(
                    color=colors,
                    line=dict(color='rgba(50, 171, 96, 1.0)', width=1)
                ),
                hovertemplate='<b>%{y}</b><br>MAPE: %{x:.2f}%<br>Rang: %{customdata}<extra></extra>',
                customdata=[i+1 for i in range(len(results_sorted))]
            )
        ])
        
        fig.update_layout(
            title={
                'text': f'🏆 {title}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#2C3E50'}
            },
            xaxis_title='MAPE (%)',
            yaxis_title='Modèles',
            height=400,  # Plus haut pour meilleure lisibilité
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False,
            font=dict(size=12),  # Police plus grande
            margin=dict(l=150, r=50, t=80, b=50)  # Plus d'espace à gauche pour les noms
        )
        
        # Ordre inversé pour meilleur en haut
        fig.update_yaxes(categoryorder='total ascending')
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#ECF0F1')
        
        return fig
    
    def create_monthly_forecast_table(self, future_forecasts, horizon=6):
        """Tableau des prévisions mensuelles"""
        if not future_forecasts:
            return pd.DataFrame()
        
        # Dernière date connue
        from datetime import datetime
        base_date = datetime.now().replace(day=1)  # Premier du mois actuel
        
        # Créer le tableau
        forecast_data = []
        
        for i in range(horizon):
            future_date = base_date.replace(month=(base_date.month + i) % 12 + 1,
                                          year=base_date.year + ((base_date.month + i) // 12))
            row_data = {
                'Mois': future_date.strftime('%Y-%m'),
                'Date': future_date
            }
            
            # Ajouter prévisions de chaque modèle
            for model_name, result in future_forecasts.items():
                if result['status'] == 'success' and i < len(result['forecast']):
                    row_data[model_name] = f"{result['forecast'][i]:,.0f}"
                else:
                    row_data[model_name] = "N/A"
            
            forecast_data.append(row_data)
        
        return pd.DataFrame(forecast_data)
    
    def display_complete_analysis(self, df, train_data, test_data, all_forecasts, 
                                results_eval, future_forecasts):
        """Affichage complet de l'analyse avec tous les graphiques"""
        
        st.header("📊 Analyse Complète des Prévisions de Ventes")
        
        # 1. Historique des données
        st.subheader("📈 Données Historiques")
        col1, col2 = st.columns([3, 1])
        
        with col1:
            hist_chart = self.create_historical_chart(df)
            st.plotly_chart(hist_chart, use_container_width=True)
        
        with col2:
            st.metric("📊 Total mois", len(df))
            st.metric("📈 Moyenne", f"{df['Ventes'].mean():.0f}")
            st.metric("📉 Min", f"{df['Ventes'].min():.0f}")
            st.metric("📊 Max", f"{df['Ventes'].max():.0f}")
        
        # 2. Performance des modèles
        st.subheader("🏆 Performance des Modèles")
        
        # Préparer données pour le graphique
        successful_models = {k: v for k, v in results_eval.items() if 'MAD' in v}
        if successful_models:
            perf_df = pd.DataFrame([
                {
                    'Modele': model,
                    'MAPE': metrics['MAPE'],
                    'MAD': metrics['MAD'],
                    'Tracking_Signal': metrics['Tracking_Signal'],
                    'Qualite': metrics['Quality']
                }
                for model, metrics in successful_models.items()
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                perf_chart = self.create_performance_comparison_chart(perf_df)
                st.plotly_chart(perf_chart, use_container_width=True)
            
            with col2:
                st.markdown("**📊 Tableau de Performance**")
                st.dataframe(
                    perf_df.sort_values('MAPE')[['Modele', 'MAPE', 'MAD', 'Qualite']], 
                    use_container_width=True
                )
        
        # 3. Comparaison visuelle des prévisions
        if len(test_data) > 0:
            st.subheader("📊 Comparaison Visuelle des Prévisions")
            comparison_chart = self.create_forecast_comparison_chart(df, all_forecasts, test_data)
            st.plotly_chart(comparison_chart, use_container_width=True)
        
        # 4. Feature Importance XGBoost
        if 'XGBoost' in all_forecasts and 'feature_importance' in all_forecasts['XGBoost']:
            st.subheader("🧠 XGBoost Feature Importance")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                feat_chart = self.create_xgboost_feature_importance_chart(
                    all_forecasts['XGBoost']['feature_importance']
                )
                if feat_chart:
                    st.plotly_chart(feat_chart, use_container_width=True)
            
            with col2:
                st.markdown("**🔍 Interprétations:**")
                interpretations = {
                    'relative_to_mean': '📊 Position vs moyenne',
                    'momentum_1': '📈 Variation mensuelle',
                    'momentum_3': '📊 Tendance 3 mois',
                    'month': '📅 Saisonnalité mensuelle',
                    'quarter': '📅 Saisonnalité trimestrielle',
                    'lag_1': '⏮️ Valeur mois précédent',
                    'rolling_mean_3': '📊 Moyenne mobile 3M',
                    'rolling_mean_6': '📊 Moyenne mobile 6M'
                }
                
                features = all_forecasts['XGBoost']['feature_importance']
                for feature, importance in list(features.items())[:6]:
                    interpretation = interpretations.get(feature, '🔧 Feature temporelle')
                    st.markdown(f"• **{feature}** ({importance:.1%}): {interpretation}")
        
        # 5. Prévisions futures
        if future_forecasts:
            st.subheader("🔮 Prévisions Futures 2025")
            
            # Graphique
            future_chart = self.create_future_forecasts_chart(df, future_forecasts)
            st.plotly_chart(future_chart, use_container_width=True)
            
            # Tableau détaillé
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("**📅 Détail des Prévisions par Modèle**")
                forecast_table = self.create_monthly_forecast_table(future_forecasts)
                if len(forecast_table) > 0:
                    display_cols = ['Mois'] + [col for col in forecast_table.columns 
                                             if col not in ['Mois', 'Date'] and col in future_forecasts]
                    st.dataframe(forecast_table[display_cols], use_container_width=True)
            
            with col2:
                # Résumé prévisions du meilleur modèle
                best_models = ['Random_Forest', 'XGBoost', 'Linear_Regression']
                best_model = None
                
                for model in best_models:
                    if model in future_forecasts and future_forecasts[model]['status'] == 'success':
                        best_model = model
                        break
                
                if best_model:
                    forecasts = future_forecasts[best_model]['forecast'][:6]
                    total_forecast = sum(forecasts)
                    avg_forecast = total_forecast / len(forecasts)
                    
                    st.markdown(f"**🏆 Résumé {best_model}**")
                    st.metric("📊 Total 6 mois", f"{total_forecast:,.0f}")
                    st.metric("📈 Moyenne/mois", f"{avg_forecast:,.0f}")
                    
                    # Croissance vs historique
                    current_avg = df['Ventes'].tail(6).mean()
                    growth = ((avg_forecast - current_avg) / current_avg) * 100
                    st.metric("📊 Croissance", f"{growth:+.1f}%")

    def create_models_performance_comparison(self, results_eval, title="Comparaison des Performances par Modèle"):
        """Graphique en barres des performances MAPE par modèle avec statuts"""
        print(f"DEBUG Performance: results_eval type={type(results_eval)}, len={len(results_eval) if results_eval else 0}")
        
        if not results_eval or len(results_eval) == 0:
            # Créer un graphique vide avec message
            fig = go.Figure()
            fig.add_annotation(
                text="Aucune donnée de performance disponible",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="gray")
            )
            fig.update_layout(
                title=title,
                height=400,
                showlegend=False
            )
            print("DEBUG Performance: Retourne graphique vide")
            return fig
            
        # Préparation des données
        models = []
        mape_values = []
        colors = []
        hover_texts = []
        
        # Tri par MAPE pour affichage
        sorted_models = sorted(results_eval.items(), key=lambda x: x[1].get('MAPE', float('inf')))
        
        for model_name, metrics in sorted_models:
            models.append(model_name.replace('_', ' '))
            mape = metrics.get('MAPE', 0)
            mape_values.append(mape)
            
            # Couleurs selon performance et statut
            score = metrics.get('Composite_Score', 0)
            if score == 0:  # Éliminé
                colors.append('#E74C3C')  # Rouge
            elif mape <= 10:  # Excellent
                colors.append('#27AE60')  # Vert
            elif mape <= 20:  # Bon
                colors.append('#F39C12')  # Orange
            else:  # À améliorer
                colors.append('#E67E22')  # Orange foncé
            
            # Hover text enrichi
            quality = metrics.get('Quality', 'N/A')
            tracking_signal = metrics.get('Tracking_Signal', 0)
            hover_texts.append(
                f"<b>{model_name.replace('_', ' ')}</b><br>"
                f"MAPE: {mape:.1f}%<br>"
                f"Tracking Signal: {tracking_signal:.2f}<br>"
                f"Score Composite: {score:.3f}<br>"
                f"Qualité: {quality}"
            )
        
        # Création du graphique
        fig = go.Figure(data=[
            go.Bar(
                y=models,  # Barres horizontales
                x=mape_values,
                orientation='h',
                marker_color=colors,
                hovertemplate='%{customdata}<extra></extra>',
                customdata=hover_texts
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="MAPE (%)",
            yaxis_title="Modèles IA",
            height=500,
            showlegend=False,
            hovermode='closest'
        )
        
        # Ligne de référence pour MAPE excellent (10%)
        fig.add_vline(x=10, line_dash="dash", line_color="green", 
                     annotation_text="MAPE Excellent (10%)")
        
        print(f"DEBUG Performance: Graphique généré avec {len(models)} modèles")
        return fig
    
    def create_seasonal_decomposition(self, df, title="Analyse des Tendances Saisonnières"):
        """Décomposition temporelle : données originales + tendance + saisonnalité"""
        print(f"DEBUG Seasonal: df type={type(df)}, len={len(df) if df is not None else 0}")
        
        if df is None or len(df) < 12:  # Minimum pour analyse saisonnière
            # Créer un graphique vide avec message
            fig = go.Figure()
            fig.add_annotation(
                text="Données insuffisantes pour analyse saisonnière (minimum 12 mois)",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="gray")
            )
            fig.update_layout(
                title=title,
                height=400,
                showlegend=False
            )
            return fig
            
        try:
            # Calcul de la tendance (moyenne mobile 12 mois)
            df_work = df.copy()
            df_work['Trend'] = df_work['Ventes'].rolling(window=12, center=True).mean()
            
            # Calcul de la saisonnalité (moyenne par mois)
            df_work['Month'] = df_work['Date'].dt.month
            monthly_avg = df_work.groupby('Month')['Ventes'].mean()
            df_work['Seasonal'] = df_work['Month'].map(monthly_avg)
            
            # Normalisation saisonnalité autour de la moyenne globale
            global_mean = df_work['Ventes'].mean()
            df_work['Seasonal'] = df_work['Seasonal'] - df_work['Seasonal'].mean() + global_mean
            
            # Résidus
            df_work['Residuals'] = df_work['Ventes'] - df_work['Trend'].fillna(df_work['Ventes'].mean()) - \
                                  (df_work['Seasonal'] - global_mean)
            
            # Création du graphique à 4 sous-graphiques
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=('Données Originales', 'Tendance', 'Saisonnalité', 'Résidus'),
                vertical_spacing=0.08
            )
            
            # Données originales
            fig.add_trace(go.Scatter(
                x=df_work['Date'], y=df_work['Ventes'],
                mode='lines+markers', name='Ventes',
                line=dict(color='#2E86C1', width=2)
            ), row=1, col=1)
            
            # Tendance
            fig.add_trace(go.Scatter(
                x=df_work['Date'], y=df_work['Trend'],
                mode='lines', name='Tendance',
                line=dict(color='#E74C3C', width=3)
            ), row=2, col=1)
            
            # Saisonnalité
            fig.add_trace(go.Scatter(
                x=df_work['Date'], y=df_work['Seasonal'],
                mode='lines', name='Saisonnalité',
                line=dict(color='#27AE60', width=2)
            ), row=3, col=1)
            
            # Résidus
            fig.add_trace(go.Scatter(
                x=df_work['Date'], y=df_work['Residuals'],
                mode='markers', name='Résidus',
                marker=dict(color='#F39C12', size=4)
            ), row=4, col=1)
            
            fig.update_layout(
                title=title,
                height=800,
                showlegend=False
            )
            
            # Mise à jour des axes
            fig.update_xaxes(title_text="Date", row=4, col=1)
            fig.update_yaxes(title_text="Ventes", row=1, col=1)
            fig.update_yaxes(title_text="Tendance", row=2, col=1)
            fig.update_yaxes(title_text="Saisonnalité", row=3, col=1)
            fig.update_yaxes(title_text="Résidus", row=4, col=1)
            
            print("DEBUG Seasonal: Graphique décomposition créé avec succès")
            return fig
            
        except Exception as e:
            print(f"Erreur décomposition saisonnière: {e}")
            # Retourner un graphique d'erreur au lieu de None
            fig = go.Figure()
            fig.add_annotation(
                text=f"Erreur lors de l'analyse saisonnière: {str(e)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="red")
            )
            fig.update_layout(
                title=title,
                height=400,
                showlegend=False
            )
            return fig
    
    def create_multi_model_forecasts_comparison(self, future_forecasts, results_eval, horizon=6, 
                                              title="Comparaison des Prévisions Multi-Modèles"):
        """Graphique comparant les prévisions de tous les modèles avec hover informatif"""
        print(f"DEBUG Multi: forecasts={len(future_forecasts) if future_forecasts else 0}, eval={len(results_eval) if results_eval else 0}")
        
        if not future_forecasts or not results_eval:
            # Créer un graphique vide avec message
            fig = go.Figure()
            fig.add_annotation(
                text="Aucune prévision multi-modèles disponible",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="gray")
            )
            fig.update_layout(
                title=title,
                height=400,
                showlegend=False
            )
            return fig
            
        # Génération des dates futures
        from datetime import datetime, timedelta
        import pandas as pd
        
        base_date = datetime(2025, 1, 1)  # Date de départ des prévisions
        # Calcul manuel des dates pour éviter DateOffset
        future_dates = []
        for i in range(horizon):
            months_to_add = i
            new_month = base_date.month + months_to_add
            new_year = base_date.year + ((new_month - 1) // 12)
            new_month = ((new_month - 1) % 12) + 1
            future_dates.append(datetime(year=new_year, month=new_month, day=1))
        
        fig = go.Figure()
        
        # Identification du champion
        champion_name = None
        best_score = 0
        for model, metrics in results_eval.items():
            score = metrics.get('Composite_Score', 0)
            if score > best_score:
                best_score = score
                champion_name = model
        
        # Couleurs et styles par statut
        model_count = 0
        for model_name, forecast_data in future_forecasts.items():
            if forecast_data.get('status') == 'success' and model_name in results_eval:
                metrics = results_eval[model_name]
                forecasts = forecast_data['forecast'][:horizon]
                
                # Déterminer couleur et style
                score = metrics.get('Composite_Score', 0)
                is_champion = (model_name == champion_name)
                is_eliminated = (score == 0)
                
                if is_champion:
                    color = '#FFD700'  # Or
                    width = 4
                    dash = None
                elif is_eliminated:
                    color = '#E74C3C'  # Rouge
                    width = 2
                    dash = 'dot'
                else:
                    # Couleurs variées pour modèles valides
                    colors_palette = ['#2E86C1', '#27AE60', '#9B59B6', '#F39C12', '#E67E22']
                    color = colors_palette[model_count % len(colors_palette)]
                    width = 2
                    dash = None
                
                # Hover template enrichi
                hover_template = f"""
                <b>{model_name.replace('_', ' ')}</b><br>
                Prévision: %{{y:,.0f}} unités<br>
                Date: %{{x}}<br>
                <br>
                <b>Métriques:</b><br>
                MAPE: {metrics.get('MAPE', 0):.1f}%<br>
                Tracking Signal: {metrics.get('Tracking_Signal', 0):.2f}<br>
                MAD: {metrics.get('MAD', 0):.0f}<br>
                RMSE: {metrics.get('RMSE', 0):.0f}<br>
                Score Composite: {score:.3f}<br>
                Qualité: {metrics.get('Quality', 'N/A')}
                <extra></extra>
                """
                
                # Ajout de la trace
                fig.add_trace(go.Scatter(
                    x=future_dates,
                    y=forecasts,
                    mode='lines+markers',
                    name=f"{model_name.replace('_', ' ')} ({metrics.get('MAPE', 0):.1f}% MAPE)",
                    line=dict(color=color, width=width, dash=dash),
                    marker=dict(size=6),
                    hovertemplate=hover_template
                ))
                
                model_count += 1
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Prévisions (unités)",
            height=600,
            hovermode='closest',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02
            )
        )
        
        print(f"DEBUG Multi: Graphique créé avec {model_count} modèles")
        return fig

def create_visualizer():
    """Factory function pour créer le visualizer"""
    return EnhancedVisualizer()