import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, 
                             mean_squared_error, r2_score, silhouette_score)
import matplotlib
matplotlib.use("Agg")

# ─────────────────────────────────────────────
#  CONFIGURATION & STYLE
# ─────────────────────────────────────────────
st.set_page_config(page_title="STATSIM v5", page_icon="📊", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .section-header {
        background-color: #0066cc; color: white; padding: 15px;
        border-radius: 10px; font-weight: bold; margin-bottom: 20px;
        text-align: center; font-size: 24px;
    }
    .metric-card {
        background-color: white; padding: 15px; border-radius: 8px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SIDEBAR - NAVIGATION
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("📂 STATSIM v5")
    uploaded_file = st.file_uploader("📁 Import CSV", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("Fichier chargé avec succès !")
        
        menu = {
            "🏠 Accueil & Types": "🔎 **Types**",
            "📊 Stats Descriptives": "📐 **Stats**",
            "🧪 Tests d'Hypothèse": "🧬 **Tests**",
            "🔗 Corrélation": "🔗 **Corrélation**",
            "📋 Fréquences": "📋 **Fréquences**",
            "🎨 Graphiques": "🎨 **Graphiques**",
            "📈 Régression": "📈 **Régression**",
            "🤖 Classification": "🤖 **Classification**"
        }
        selection = st.radio("Menu principal", list(menu.keys()))

# ─────────────────────────────────────────────
#  CONTENU PRINCIPAL
# ─────────────────────────────────────────────
if not uploaded_file:
    st.info("👋 Bienvenue ! Veuillez charger un fichier CSV pour activer les outils.")
else:
    # --- ACCUEIL & TYPES ---
    if selection == "🏠 Accueil & Types":
        st.markdown('<div class="section-header">🔎 DÉTECTION DES TYPES DE VARIABLES</div>', unsafe_allow_html=True)
        st.write(df.head(10))
        
        types_info = []
        for col in df.columns:
            nu = df[col].nunique()
            dtype = df[col].dtype
            if nu == 2: t = "Binaire"
            elif nu < 10 and dtype == 'object': t = "Ordinale/Catégorielle"
            elif np.issubdtype(dtype, np.number): t = "Continue"
            else: t = "ID / Texte"
            types_info.append({"Variable": col, "Type Détecté": t, "Unique": nu})
        st.table(pd.DataFrame(types_info))

    # --- TESTS D'HYPOTHÈSE (CODE CORRIGÉ) ---
    elif selection == "🧪 Tests d'Hypothèse":
        st.markdown('<div class="section-header">🧬 TESTS D\'HYPOTHÈSE & ZONES DE REJET</div>', unsafe_allow_html=True)
        col1, col2 = st.columns([1, 2])
        
        with col1:
            test = st.selectbox("Test", ["Shapiro-Wilk (Normalité)", "T-Test (2 éch.)", "Chi-Deux (Indépendance)"])
            alpha = st.slider("Seuil α", 0.01, 0.10, 0.05)
            
            if test == "Shapiro-Wilk (Normalité)":
                v1 = st.selectbox("Variable", df.select_dtypes(include=np.number).columns)
            elif test == "T-Test (2 éch.)":
                v1 = st.selectbox("Numérique (Y)", df.select_dtypes(include=np.number).columns)
                v2 = st.selectbox("Groupe (X)", df.columns)
            else:
                v1 = st.selectbox("Variable 1", df.columns)
                v2 = st.selectbox("Variable 2", df.columns)
            
            run = st.button("CALCULER LE TEST")

        with col2:
            if run:
                try:
                    if test == "Shapiro-Wilk (Normalité)":
                        s, p = stats.shapiro(df[v1].dropna())
                        st.metric("P-Value", f"{p:.4f}")
                        if p > alpha: st.success("Distribution Normale (H0 gardée)")
                        else: st.error("Distribution Non Normale (H0 rejetée)")

                    elif test == "T-Test (2 éch.)":
                        gps = df[v2].unique()
                        if len(gps) == 2:
                            g1 = df[df[v2]==gps[0]][v1].dropna()
                            g2 = df[df[v2]==gps[1]][v1].dropna()
                            s, p = stats.ttest_ind(g1, g2)
                            st.metric("P-Value", f"{p:.4f}")
                            if p < alpha: st.error("Différence significative entre moyennes")
                            else: st.success("Pas de différence significative")
                except Exception as e: st.error(f"Erreur: {e}")

    # --- FRÉQUENCES & OGIVE ---
    elif selection == "📋 Fréquences":
        st.markdown('<div class="section-header">📋 TABLEAU DE FRÉQUENCES CUMULÉES</div>', unsafe_allow_html=True)
        var = st.selectbox("Variable", df.columns)
        
        freq = df[var].value_counts().sort_index().reset_index()
        freq.columns = [var, 'Absolue']
        freq['Relative %'] = (freq['Absolue'] / len(df) * 100).round(2)
        freq['Cumulée'] = freq['Absolue'].cumsum()
        
        st.dataframe(freq)
        
        fig, ax = plt.subplots()
        ax.plot(freq[var].astype(str), freq['Cumulée'], marker='o', color='#e8284a')
        plt.title("Ogive des fréquences cumulées")
        st.pyplot(fig)

    # --- CLASSIFICATION (CODE ROBUSTE ANTI-ERREUR) ---
    elif selection == "🤖 Classification":
        st.markdown('<div class="section-header">🤖 CLASSIFICATION & MACHINE LEARNING</div>', unsafe_allow_html=True)
        
        target = st.selectbox("Variable Cible (Y)", df.columns)
        features = st.multiselect("Prédicteurs (X)", [c for c in df.columns if c != target])
        
        algo = st.selectbox("Modèle", ["Random Forest", "KNN", "Logistic Regression", "SVM", "Decision Tree", "K-Means"])

        if st.button("🚀 ENTRAÎNER") and features:
            try:
                # Préparation
                X = pd.get_dummies(df[features], drop_first=True).fillna(0)
                y = df[target]
                if y.dtype == 'object': y = LabelEncoder().fit_transform(y.astype(str))
                
                X_s = StandardScaler().fit_transform(X)
                
                # Correction du CV (L'erreur que vous aviez)
                counts = np.bincount(y)
                min_c = np.min(counts) if len(counts) > 0 else 0
                
                # On sécurise le paramètre cv
                cv_secure = int(max(2, min(5, min_c))) if min_c > 1 else 2

                # Sélection du modèle
                if algo == "Random Forest": model = RandomForestClassifier()
                elif algo == "KNN": model = KNeighborsClassifier()
                elif algo == "SVM": model = SVC(probability=True)
                elif algo == "Logistic Regression": model = LogisticRegression()
                elif algo == "Decision Tree": model = DecisionTreeClassifier()
                else: model = KMeans(n_clusters=3)

                # Entraînement
                if algo != "K-Means":
                    if min_c > 1:
                        score = cross_val_score(model, X_s, y, cv=cv_secure).mean()
                        st.metric("Précision (CV Accuracy)", f"{score:.2%}")
                    model.fit(X_s, y)
                    st.success(f"Modèle {algo} entraîné !")
                else:
                    model.fit(X_s)
                    st.write("Clusters créés.")

            except Exception as e:
                st.error(f"Erreur lors de l'entraînement : {e}")