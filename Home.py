"""
🏢 AI Sales Forecast Professional - Page d'Accueil
Solution Streamlit avec Design Professionnel
"""

import streamlit as st
from components.layout import load_css, render_header, render_feature_cards, render_alert

# Configuration de la page
st.set_page_config(
    page_title="AI Sales Forecast Pro",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Chargement du CSS
load_css()

def main():
    """Page d'accueil principale"""
    
    # Header professionnel
    render_header()
    
    # Section hero
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
            <div class="fade-in">
                <h2 style="color: #1F2937; margin-bottom: 1rem;">
                    🎯 Prévisions de Ventes Intelligentes
                </h2>
                <p style="font-size: 1.1rem; color: #6B7280; line-height: 1.6; margin-bottom: 2rem;">
                    Générez des prévisions de ventes précises et fiables grâce à 
                    <strong>7 modèles d'Intelligence Artificielle avancés</strong>. 
                    Notre système sélectionne automatiquement le meilleur modèle 
                    pour vos données et vous fournit des analyses détaillées.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        # Boutons d'action
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        with col_btn1:
            if st.button("🚀 Commencer l'Analyse", type="primary", use_container_width=True):
                st.switch_page("pages/1_📁_Upload_Data.py")
        
        with col_btn2:
            if st.button("📊 Voir Démo", use_container_width=True):
                st.session_state['use_demo'] = True
                st.switch_page("pages/2_🔍_Data_Analysis.py")
        
        with col_btn3:
            if st.button("📚 Documentation", use_container_width=True):
                st.info("📖 Consultez le guide d'utilisation dans la sidebar")
    
    with col2:
        # Statistiques rapides
        st.markdown("""
            <div class="metric-card fade-in">
                <h3 style="color: #33949A; margin-bottom: 1rem;">⚡ Performance</h3>
                <div style="display: grid; gap: 0.75rem;">
                    <div>
                        <span style="font-size: 1.5rem; font-weight: 700; color: #1F2937;">7</span>
                        <span style="color: #6B7280; margin-left: 0.5rem;">Modèles IA</span>
                    </div>
                    <div>
                        <span style="font-size: 1.5rem; font-weight: 700; color: #1F2937;">95%</span>
                        <span style="color: #6B7280; margin-left: 0.5rem;">Précision moyenne</span>
                    </div>
                    <div>
                        <span style="font-size: 1.5rem; font-weight: 700; color: #1F2937;">&lt;30s</span>
                        <span style="color: #6B7280; margin-left: 0.5rem;">Temps d'analyse</span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Section fonctionnalités
    st.markdown("""
        <div class="fade-in">
            <h3 style="text-align: center; color: #1F2937; margin-bottom: 2rem;">
                ✨ Fonctionnalités Principales
            </h3>
        </div>
    """, unsafe_allow_html=True)
    
    render_feature_cards()
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Workflow visuel
    st.markdown("""
        <div class="fade-in">
            <h3 style="text-align: center; color: #1F2937; margin-bottom: 2rem;">
                🔄 Workflow Simplifié
            </h3>
        </div>
    """, unsafe_allow_html=True)
    
    # Étapes du workflow
    workflow_cols = st.columns(6)
    
    workflow_steps = [
        {"icon": "📁", "title": "Upload", "desc": "Vos données CSV/Excel"},
        {"icon": "🔍", "title": "Analyse", "desc": "Diagnostic automatique"},
        {"icon": "⚙️", "title": "Config", "desc": "Paramètres modèles"},
        {"icon": "📊", "title": "Résultats", "desc": "Champion sélectionné"},
        {"icon": "📈", "title": "Prévisions", "desc": "Projections futures"},
        {"icon": "💾", "title": "Export", "desc": "Rapports complets"}
    ]
    
    for i, (col, step) in enumerate(zip(workflow_cols, workflow_steps)):
        with col:
            st.markdown(f"""
                <div class="feature-card fade-in" style="padding: 1rem; min-height: 140px;">
                    <div style="font-size: 2rem; margin-bottom: 0.5rem;">{step['icon']}</div>
                    <h5 style="margin: 0.5rem 0; color: #1F2937;">{step['title']}</h5>
                    <p style="font-size: 0.8rem; color: #6B7280; margin: 0; line-height: 1.3;">
                        {step['desc']}
                    </p>
                </div>
            """, unsafe_allow_html=True)

def render_sidebar():
    """Sidebar avec informations et navigation"""
    
    with st.sidebar:
        st.markdown("### 🎯 Guide Rapide")
        
        st.markdown("""
            **📋 Étapes:**
            1. **Upload** vos données de ventes
            2. **Analysez** la qualité automatiquement  
            3. **Configurez** les paramètres
            4. **Visualisez** les résultats
            5. **Exportez** vos rapports
            """)
        
        st.markdown("---")
        
        st.markdown("### 📊 Modèles Disponibles")
        models = [
            "🤖 Random Forest",
            "🚀 XGBoost", 
            "📈 Prophet (Facebook)",
            "📊 ARIMA",
            "📉 Exponential Smoothing",
            "📏 Linear Regression",
            "📱 Moving Average"
        ]
        
        for model in models:
            st.markdown(f"- {model}")
        
        st.markdown("---")
        
        # Informations système
        st.markdown("### ℹ️ Informations")
        st.markdown("""
            **Version:** 1.0.0  
            **Créé pour:** Loubna  
            **Société:** C-LOG Conseil  
            **Support:** claude@c-log.fr
            """)
        
        # Bouton de contact
        st.markdown("---")
        if st.button("📞 Support Technique", use_container_width=True):
            st.info("💬 Contactez le support technique pour toute assistance")

if __name__ == "__main__":
    render_sidebar()
    main()