"""
Composants de layout et navigation pour l'application Streamlit
"""

import streamlit as st
from pathlib import Path

def load_css():
    """Charge le CSS personnalisé"""
    css_file = Path(__file__).parent.parent / "styles" / "main.css"
    
    if css_file.exists():
        with open(css_file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("Fichier CSS non trouvé")

def render_header():
    """Affiche l'en-tête professionnel avec logo C-LOG Conseil"""
    st.markdown("""
        <div class="header-container fade-in">
            <div style="text-align: center; margin-top: 0.5rem;">
                <h1 style="margin: 0; font-size: 1.8rem; color: white;">🏢 AI Sales Forecast Professional</h1>
                <p style="margin: 0; font-size: 1rem; opacity: 0.9;">Solution d'Intelligence Artificielle pour Prévisions de Ventes</p>
            </div>
            <div style="position: absolute; top: 20px; right: 20px; border: 2px solid white; padding: 8px 12px; border-radius: 5px;">
                <span style="color: white; font-weight: 600;">C-LOG CONSEIL</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_navigation_info():
    """Affiche les informations de navigation dans la sidebar"""
    with st.sidebar:
        st.markdown("### 📋 Navigation")
        
        # Indicateur de progression
        pages = [
            "🏠 Accueil", 
            "📁 Upload", 
            "🔍 Analyse", 
            "⚙️ Configuration",
            "📊 Résultats", 
            "📈 Prévisions",
            "💾 Export"
        ]
        
        current_page = st.session_state.get('current_page', 'Accueil')
        
        for i, page in enumerate(pages):
            if page.split(' ', 1)[1] == current_page:
                st.markdown(f"**→ {page}**")
            else:
                st.markdown(f"   {page}")

def render_feature_cards():
    """Affiche les cartes de fonctionnalités"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="feature-card fade-in">
                <div class="feature-icon" style="color: #33949A;">🤖</div>
                <h4>7 Modèles IA Avancés</h4>
                <p style="color: #6B7280; margin: 0;">Random Forest, XGBoost, Prophet, ARIMA et plus</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="feature-card fade-in" style="margin-top: 1rem;">
                <div class="feature-icon" style="color: #C3AA13;">📊</div>
                <h4>Interface Intuitive</h4>
                <p style="color: #6B7280; margin: 0;">Design moderne avec navigation claire</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="feature-card fade-in">
                <div class="feature-icon" style="color: #10B981;">🎯</div>
                <h4>Sélection Automatique</h4>
                <p style="color: #6B7280; margin: 0;">Le meilleur modèle choisi automatiquement</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
            <div class="feature-card fade-in" style="margin-top: 1rem;">
                <div class="feature-icon" style="color: #F59E0B;">🌐</div>
                <h4>Exports Professionnels</h4>
                <p style="color: #6B7280; margin: 0;">Excel, HTML et rapports détaillés</p>
            </div>
        """, unsafe_allow_html=True)

def render_metric_card(title, value, delta=None, color="primary"):
    """Affiche une carte métrique"""
    color_map = {
        "primary": "#33949A",
        "secondary": "#C3AA13", 
        "success": "#10B981",
        "warning": "#F59E0B",
        "error": "#EF4444"
    }
    
    card_color = color_map.get(color, "#33949A")
    delta_html = ""
    
    if delta:
        # Handle both numeric and string deltas
        if isinstance(delta, (int, float)):
            delta_color = "#10B981" if delta > 0 else "#EF4444"
            delta_icon = "↗️" if delta > 0 else "↘️"
            delta_display = str(delta)
        else:
            # For string deltas, check if it starts with + or contains positive indicator
            delta_str = str(delta)
            is_positive = delta_str.startswith('+') or 'vs médiane' in delta_str
            delta_color = "#10B981" if is_positive else "#EF4444"
            delta_icon = "↗️" if is_positive else "↘️"
            # Nettoyer l'affichage du delta - échapper les caractères HTML
            delta_display = delta_str.replace('<', '&lt;').replace('>', '&gt;')
        
        delta_html = f"""
            <div style="color: {delta_color}; font-size: 0.9rem; margin-top: 0.5rem;">
                {delta_icon} {delta_display}
            </div>
        """
    
    st.markdown(f"""
        <div class="metric-card fade-in">
            <div style="color: {card_color}; font-size: 0.9rem; font-weight: 600; margin-bottom: 0.5rem;">
                {title}
            </div>
            <div style="font-size: 1.8rem; font-weight: 700; color: #1F2937; margin-bottom: 0.25rem;">
                {value}
            </div>
            {delta_html}
        </div>
    """, unsafe_allow_html=True)

def render_status_badge(status):
    """Affiche un badge de statut coloré"""
    status_map = {
        "excellent": {"class": "status-excellent", "text": "🟢 EXCELLENT"},
        "good": {"class": "status-good", "text": "🟡 BON"},
        "acceptable": {"class": "status-acceptable", "text": "🟨 ACCEPTABLE"},
        "champion": {"class": "status-excellent", "text": "👑 CHAMPION"}
    }
    
    badge_info = status_map.get(status.lower(), {"class": "status-acceptable", "text": status})
    
    return f"""
        <span class="status-badge {badge_info['class']}">
            {badge_info['text']}
        </span>
    """

def render_progress_workflow(current_step, total_steps=6):
    """Affiche la progression du workflow"""
    progress = current_step / total_steps
    
    st.markdown("### 📈 Progression")
    st.progress(progress)
    st.caption(f"Étape {current_step}/{total_steps}")
    
    # Étapes détaillées
    steps = [
        "📁 Upload des données",
        "🔍 Analyse et nettoyage", 
        "⚙️ Configuration modèles",
        "📊 Génération résultats",
        "📈 Prévisions futures",
        "💾 Export final"
    ]
    
    for i, step in enumerate(steps, 1):
        if i <= current_step:
            st.markdown(f"✅ {step}")
        elif i == current_step + 1:
            st.markdown(f"⏳ {step}")
        else:
            st.markdown(f"⏸️ {step}")

def render_alert(message, alert_type="info"):
    """Affiche une alerte colorée"""
    alert_classes = {
        "success": "alert-success",
        "warning": "alert-warning", 
        "error": "alert-error",
        "info": "alert-info"
    }
    
    alert_class = alert_classes.get(alert_type, "alert-info")
    
    st.markdown(f"""
        <div class="{alert_class} fade-in">
            {message}
        </div>
    """, unsafe_allow_html=True)