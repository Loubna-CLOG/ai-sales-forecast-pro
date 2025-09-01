# 🏢 AI Sales Forecast Professional - Streamlit Version

## 🚀 Application Streamlit Professionnelle

Version moderne et redesignée de l'application AI Sales Forecast avec :
- ✅ **Interface multi-pages** avec navigation fluide
- ✅ **Design professionnel** niveau entreprise  
- ✅ **7 modèles IA** complets migrés
- ✅ **UX optimisée** avec workflow guidé

## 📦 Installation

### Prérequis
- Python 3.8+
- pip

### Installation des dépendances
```bash
cd 03-streamlit-app
pip install -r requirements.txt
```

## 🚀 Lancement

### Commande de base
```bash
streamlit run Home.py
```

### Avec options
```bash
streamlit run Home.py --server.port 8501 --server.headless true
```

## 📱 Navigation

### 6 Pages Principales
1. **🏠 Home** - Page d'accueil avec présentation
2. **📁 Upload Data** - Import CSV/Excel avec validation
3. **🔍 Data Analysis** - Diagnostic et nettoyage professionnel
4. **⚙️ Model Config** - Configuration des 7 modèles IA
5. **📊 Results** - Dashboard avec champion et métriques
6. **📈 Forecasts** - Prévisions futures et visualisations
7. **💾 Export** - Téléchargements Excel/HTML/CSV

### Workflow Utilisateur
```
Home → Upload → Analysis → Config → Results → Forecasts → Export
```

## 🎨 Design System

### Couleurs
- **Primary**: #33949A (Bleu-vert C-LOG)
- **Secondary**: #C3AA13 (Doré accents)
- **Success**: #10B981 (Vert)
- **Warning**: #F59E0B (Orange)
- **Error**: #EF4444 (Rouge)

### Typography
- **Font**: Inter (Google Fonts)
- **Hiérarchie**: H1/H2/H3 + Body + Caption

### Composants
- Cards avec ombres subtiles
- Boutons avec états hover
- Métriques colorées
- Progress bars animées
- Alertes contextuelless

## 🤖 Modèles IA Intégrés

1. **Random Forest** - Ensemble learning robuste
2. **XGBoost** - Gradient boosting haute performance
3. **Prophet** - Modèle Facebook pour saisonnalité
4. **ARIMA** - Analyse de séries temporelles
5. **Exponential Smoothing** - Lissage exponentiel
6. **Linear Regression** - Régression linéaire
7. **Moving Average** - Moyennes mobiles

## 📊 Fonctionnalités

### Analyse des Données
- Upload CSV/Excel avec validation
- Diagnostic automatique de qualité
- Nettoyage professionnel des outliers
- Visualisations interactives Plotly

### Modélisation
- Sélection intelligente des modèles
- Configuration des paramètres
- Validation croisée automatique
- Score composite pour sélection champion

### Résultats
- Dashboard avec métriques complètes
- Comparaisons de performance
- Classement automatique des modèles
- Interprétation des résultats

### Prévisions
- Projections futures configurables
- Graphiques historique + prévisions
- Comparaison multi-modèles
- Intervalles de confiance estimés

### Export
- Excel professionnel (6 feuilles)
- Rapport HTML interactif
- Fichiers CSV séparés
- Prêt pour intégration

## 🔧 Configuration

### Variables d'Environnement
```bash
# Optionnel - configuration avancée
export STREAMLIT_SERVER_PORT=8501
export STREAMLIT_SERVER_HEADLESS=true
```

### Personnalisation CSS
Le fichier `styles/main.css` contient tous les styles personnalisés.

### Logo et Assets
Les assets sont dans le dossier `assets/` avec le logo C-LOG Conseil.

## 📈 Performance

### Optimisations
- Session state pour persistance des données
- Caching Streamlit pour calculs
- Lazy loading des graphiques
- Composants modulaires réutilisables

### Benchmarks
- Upload: < 5 secondes
- Analyse: < 10 secondes  
- Modélisation: 20-60 secondes (selon nb modèles)
- Export: 5-15 secondes

## 🐛 Debugging

### Logs Streamlit
```bash
streamlit run Home.py --logger.level debug
```

### Variables de Session
Utilisez `st.write(st.session_state)` pour débugger l'état.

## 🚀 Déploiement

### Streamlit Cloud
1. Push sur GitHub
2. Connecter à Streamlit Cloud
3. Configurer les secrets si nécessaire
4. Déployer automatiquement

### Docker (optionnel)
```dockerfile
FROM python:3.9-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "Home.py"]
```

## 📞 Support

- **Documentation**: README et commentaires inline
- **Issues**: GitHub Issues
- **Contact**: Support C-LOG Conseil

## 📝 Changelog

### v1.0.0 (Août 2025)
- ✅ Migration complète depuis Gradio
- ✅ Interface multi-pages professionnelle
- ✅ Design system cohérent
- ✅ 7 modèles IA intégrés
- ✅ Workflow utilisateur optimisé
- ✅ Exports multiples formats

---

**🏢 Développé pour C-LOG Conseil par Claude Code**