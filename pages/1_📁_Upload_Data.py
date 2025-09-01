"""
📁 Upload des Données - Page 1
Interface moderne pour l'upload et l'aperçu des données
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

# Ajouter le répertoire utils au path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from components.layout import load_css, render_header, render_alert, render_progress_workflow

# Configuration de la page
st.set_page_config(
    page_title="Upload Data - AI Sales Forecast",
    page_icon="📁",
    layout="wide"
)

# Chargement du CSS
load_css()

def load_file_data(file):
    """Charge les données depuis un fichier CSV ou Excel"""
    try:
        file_extension = file.name.lower().split('.')[-1]
        
        if file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(file)
        elif file_extension == 'csv':
            # Essayer plusieurs formats CSV courants
            try:
                # Format standard avec virgule
                df = pd.read_csv(file, encoding='utf-8')
            except (UnicodeDecodeError, pd.errors.ParserError):
                try:
                    # Format français avec point-virgule et BOM
                    file.seek(0)  # Reset file pointer
                    df = pd.read_csv(file, sep=';', encoding='utf-8-sig')
                except (UnicodeDecodeError, pd.errors.ParserError):
                    try:
                        # Format avec point-virgule sans BOM
                        file.seek(0)
                        df = pd.read_csv(file, sep=';', encoding='utf-8')
                    except (UnicodeDecodeError, pd.errors.ParserError):
                        try:
                            # Fallback encoding
                            file.seek(0)
                            df = pd.read_csv(file, encoding='latin-1')
                        except UnicodeDecodeError:
                            file.seek(0)
                            df = pd.read_csv(file, encoding='cp1252')
        else:
            st.error(f"❌ Format de fichier non supporté: {file_extension}")
            return None
        
        return df
        
    except Exception as e:
        st.error(f"❌ Erreur lecture fichier: {str(e)}")
        return None

def create_demo_data():
    """Génère des données de démonstration"""
    dates = pd.date_range('2022-01-01', '2024-12-01', freq='MS')
    np.random.seed(42)
    
    # Simulation données réalistes
    base_trend = 2500 + np.arange(len(dates)) * 25
    seasonal = 400 * np.sin(np.arange(len(dates)) * 2 * np.pi / 12)
    noise = np.random.normal(0, 150, len(dates))
    sales = base_trend + seasonal + noise
    sales = np.maximum(sales, 1000)
    
    return pd.DataFrame({
        'Date': dates,
        'Ventes': sales.astype(int)
    })

def validate_data(df):
    """Valide la structure des données"""
    issues = []
    suggestions = []
    
    # Vérification colonnes
    date_col = None
    sales_col = None
    
    for col in df.columns:
        if any(d in col.lower() for d in ['date', 'period', 'mois']):
            date_col = col
        elif any(s in col.lower() for s in ['vente', 'sales', 'chiffre']):
            sales_col = col
    
    if not date_col:
        issues.append("❌ Aucune colonne de dates détectée")
        suggestions.append("💡 Renommez votre colonne de dates en 'Date'")
    
    if not sales_col:
        issues.append("❌ Aucune colonne de ventes détectée") 
        suggestions.append("💡 Renommez votre colonne de ventes en 'Ventes' ou 'Sales'")
    
    if date_col and sales_col:
        # Validation des données
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            df[sales_col] = pd.to_numeric(df[sales_col], errors='coerce')
            
            # Vérification valeurs manquantes
            missing_dates = df[date_col].isna().sum()
            missing_sales = df[sales_col].isna().sum()
            
            if missing_dates > 0:
                issues.append(f"⚠️ {missing_dates} dates manquantes")
                suggestions.append("💡 Vérifiez le format des dates (YYYY-MM-DD)")
            
            if missing_sales > 0:
                issues.append(f"⚠️ {missing_sales} valeurs de ventes manquantes")
                suggestions.append("💡 Remplacez les cellules vides par des valeurs numériques")
            
            # Vérification période
            if len(df) < 12:
                issues.append(f"⚠️ Seulement {len(df)} mois de données")
                suggestions.append("💡 Recommandation: minimum 18 mois pour de bonnes prévisions")
            
        except Exception as e:
            issues.append(f"❌ Erreur validation: {str(e)}")
    
    return issues, suggestions, date_col, sales_col

def main():
    """Page principale d'upload"""
    
    # Header
    render_header()
    
    # Progress workflow
    render_progress_workflow(1, 6)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Section principale
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
            <div class="fade-in">
                <h2>📁 Upload de vos Données</h2>
                <p style="color: #6B7280; margin-bottom: 2rem;">
                    Importez vos données de ventes au format CSV ou Excel. 
                    Assurez-vous d'avoir une colonne Date et une colonne Ventes.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Tabs pour upload ou démo
        tab1, tab2 = st.tabs(["📄 Importer un fichier", "🎯 Utiliser les données démo"])
        
        with tab1:
            uploaded_file = st.file_uploader(
                "Sélectionnez votre fichier",
                type=['csv', 'xlsx', 'xls'],
                help="Formats supportés: CSV, Excel (.xlsx, .xls)"
            )
            
            if uploaded_file is not None:
                with st.spinner("📊 Chargement des données..."):
                    df = load_file_data(uploaded_file)
                
                if df is not None:
                    st.session_state['uploaded_data'] = df
                    st.session_state['use_demo'] = False
                    st.session_state['file_name'] = uploaded_file.name
                    
                    render_alert(
                        f"✅ Fichier '{uploaded_file.name}' chargé avec succès ! ({len(df)} lignes)", 
                        "success"
                    )
        
        with tab2:
            if st.button("🎯 Générer Données Démo", type="primary"):
                demo_data = create_demo_data()
                st.session_state['uploaded_data'] = demo_data
                st.session_state['use_demo'] = True
                st.session_state['file_name'] = "Données de démonstration"
                
                render_alert(
                    "🎯 Données de démonstration générées (36 mois de ventes)", 
                    "success"
                )
    
    with col2:
        # Instructions et aide
        st.markdown("""
            <div class="metric-card fade-in">
                <h3 style="color: #33949A; margin-bottom: 1rem;">📋 Format Requis</h3>
                <div style="font-size: 0.9rem; color: #6B7280;">
                    <strong>Colonnes obligatoires :</strong><br>
                    • <strong>Date</strong> : Format YYYY-MM-DD<br>
                    • <strong>Ventes</strong> : Unités vendues<br><br>
                    
                    <strong>Recommandations :</strong><br>
                    • Minimum 18 mois de données<br>
                    • Fréquence mensuelle<br>
                    • Pas de valeurs manquantes<br><br>
                    
                    <strong>Exemple :</strong><br>
                    <code>Date,Ventes<br>
                    2023-01-01,2500<br>
                    2023-02-01,2600</code>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    # Aperçu et validation des données
    if 'uploaded_data' in st.session_state:
        df = st.session_state['uploaded_data']
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        # Validation
        st.markdown("""
            <div class="fade-in">
                <h3>🔍 Aperçu et Validation</h3>
            </div>
        """, unsafe_allow_html=True)
        
        issues, suggestions, date_col, sales_col = validate_data(df)
        
        col_val1, col_val2 = st.columns(2)
        
        with col_val1:
            if not issues:
                render_alert("✅ Données validées avec succès !", "success")
            else:
                st.markdown("**⚠️ Problèmes détectés :**")
                for issue in issues:
                    st.markdown(f"- {issue}")
        
        with col_val2:
            if suggestions:
                st.markdown("**💡 Suggestions d'amélioration :**")
                for suggestion in suggestions:
                    st.markdown(f"- {suggestion}")
        
        # Aperçu du dataframe
        st.markdown("### 📊 Aperçu des Données")
        
        col_info1, col_info2, col_info3 = st.columns(3)
        
        with col_info1:
            st.metric("📈 Nombre de lignes", f"{len(df):,}")
        with col_info2:
            st.metric("📅 Colonnes", len(df.columns))
        with col_info3:
            if date_col and sales_col:
                try:
                    df_temp = df.copy()
                    df_temp[sales_col] = pd.to_numeric(df_temp[sales_col], errors='coerce')
                    avg_sales = df_temp[sales_col].mean()
                    st.metric("💰 Ventes moyennes", f"{avg_sales:,.0f}")
                except:
                    st.metric("💰 Ventes moyennes", "N/A")
        
        # Tableau avec pagination
        st.dataframe(
            df, 
            use_container_width=True,
            height=300
        )
        
        # Bouton continuer
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        
        with col_btn2:
            if not issues or len([i for i in issues if "❌" in i]) == 0:  # Seulement warnings OK
                if st.button("➡️ Continuer vers l'Analyse", type="primary", use_container_width=True):
                    st.switch_page("pages/2_🔍_Data_Analysis.py")
            else:
                st.button("❌ Corrigez les erreurs d'abord", disabled=True, use_container_width=True)

def render_sidebar():
    """Sidebar avec informations"""
    with st.sidebar:
        st.markdown("### 📁 Upload des Données")
        
        if 'uploaded_data' in st.session_state:
            df = st.session_state['uploaded_data']
            file_name = st.session_state.get('file_name', 'Fichier')
            
            st.success(f"✅ {file_name}")
            st.info(f"📊 {len(df)} lignes chargées")
            
            # Colonnes détectées
            st.markdown("**Colonnes détectées:**")
            for col in df.columns:
                st.markdown(f"- {col}")
        
        else:
            st.info("🔄 En attente d'upload...")
        
        st.markdown("---")
        
        # Aide
        st.markdown("### 💡 Conseils")
        st.markdown("""
            - **Format CSV** : Séparateur virgule
            - **Dates** : Format YYYY-MM-DD
            - **Noms colonnes** : Date, Ventes
            - **Encodage** : UTF-8 recommandé
            """)

if __name__ == "__main__":
    render_sidebar()
    main()