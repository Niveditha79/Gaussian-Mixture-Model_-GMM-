import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Set page parameters
st.set_page_config(
    page_title="GMM Soft Clustering Studio",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODERN ALABASTER & COCONUT SOFT LIGHT THEME CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    /* Base Body Structure */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #FAF9F6 !important; /* Soft Warm Alabaster */
        color: #2E2521 !important; /* Muted Charcoal */
    }
    
    /* Elegant Clean Boutique Header */
    .studio-banner {
        background-color: #FFFFFF;
        padding: 35px 40px;
        border-radius: 14px;
        border: 1px solid #EAE6DF;
        margin-bottom: 25px;
        box-shadow: 0 4px 20px rgba(203, 195, 185, 0.12);
    }
    .studio-title {
        font-size: 30px;
        color: #4A3E3D; /* Deep Espresso */
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .studio-subtitle {
        font-size: 14px;
        color: #8C7A78;
        margin-top: 6px;
    }
    
    /* Completely Light-Mode Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #F4EFEA !important; /* Soft Linen Warm Gray */
        border-right: 1px solid #E6DDD5 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #4A3E3D !important; /* Espresso text color */
    }
    
    /* Soft Paper Canvas Cards */
    div[data-testid="stVerticalBlockBorderOnly"] {
        background-color: #FFFFFF !important;
        border: 1px solid #EAE6DF !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 10px rgba(203, 195, 185, 0.08) !important;
        padding: 20px !important;
    }
    
    /* Soft Prediction Profile Card */
    .prob-card {
        background: #FFFFFF;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #EAE6DF;
        border-left: 6px solid #C4A484; /* Soft Warm Gold/Brass */
        box-shadow: 0 4px 12px rgba(203, 195, 185, 0.1);
        margin-bottom: 20px;
    }
    .prob-title {
        font-size: 11px;
        color: #8C7A78;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .prob-value {
        font-size: 24px;
        font-weight: 700;
        color: #4A3E3D;
        margin: 6px 0;
    }
    .prob-desc {
        font-size: 14px;
        color: #615554;
        line-height: 1.5;
    }
    </style>
""", unsafe_allow_html=True)

# Custom KPI Card Helper (Boutique Light)
def boutique_metric_card(title, value, description, icon, color="#C4A484"):
    return f"""
    <div style="background-color: #FFFFFF; padding: 20px; border-radius: 12px; 
                border: 1px solid #EAE6DF; border-top: 4px solid {color}; 
                box-shadow: 0 4px 10px rgba(203,195,185,0.05); display: flex; flex-direction: column; justify-content: space-between;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 10px; color: #8C7A78; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">{title}</span>
            <span style="font-size: 18px;">{icon}</span>
        </div>
        <div style="font-size: 24px; font-weight: 700; color: #4A3E3D; margin: 8px 0;">{value}</div>
        <div style="font-size: 12px; color: #8C7A78;">{description}</div>
    </div>
    """

# --- Header Banner ---
st.markdown("""
    <div class="studio-banner">
        <div class="studio-title">🧬 GMM Probabilistic Segmentation Studio</div>
        <div class="studio-subtitle">An executive interface mapping shopping client demographics into overlapping bell curves (soft clustering).</div>
    </div>
""", unsafe_allow_html=True)

# Load dataset
@st.cache_data
def load_mall_dataset():
    path = "data/Mall_Customers.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

df = load_mall_dataset()

if df is None:
    st.error("⚠️ 'data/Mall_Customers.csv' not found. Please place the file in the data folder.")
    st.stop()

# Segment configuration parameters
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].dropna()

# Standardize values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- WORKSPACE CONTROLLER SIDEBAR ---
st.sidebar.markdown("### 🛠️ GMM Tuners", unsafe_allow_html=True)

# 1. Covariance structure parameter
covariance_type = st.sidebar.selectbox(
    "Covariance Structure",
    options=["full", "tied", "diag", "spherical"],
    index=0,
    help="Determines geometric freedoms of components. 'full' enables rotated, multi-directional customer ellipsoids."
)

# 2. Number of mixtures (Components)
k_val = st.sidebar.slider("Number of Mixtures (K)", min_value=2, max_value=8, value=5)

# --- LIVE WORKSPACE CALCULATIONS ---
gmm = GaussianMixture(n_components=k_val, covariance_type=covariance_type, random_state=42)
labels = gmm.fit_predict(X_scaled)
probabilities = gmm.predict_proba(X_scaled)

# Calculate maximum likelihood membership values for sizing transparencies
max_likelihood_probs = np.max(probabilities, axis=1)

# Append dynamic classification metrics to working dataset
df_workspace = df.copy()
df_workspace['Segment'] = labels
df_workspace['Segment_Name'] = df_workspace['Segment'].apply(lambda x: f"Segment {x}")
df_workspace['Probability'] = max_likelihood_probs

# Calculate mathematical performance metrics
aic_val = gmm.aic(X_scaled)
bic_val = gmm.bic(X_scaled)

# --- PANEL ROW 1: LIVE STATS ---
st.markdown("### 📊 Metrics Summary")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(boutique_metric_card("Total Retail Database", f"{len(df)} Users", "Complete footprint", "👥", "#4A3E3D"), unsafe_allow_html=True)
with c2:
    st.markdown(boutique_metric_card("Normal Mixtures (K)", f"{k_val} Components", "Overlapping distributions", "🧬", "#C4A484"), unsafe_allow_html=True)
with c3:
    st.markdown(boutique_metric_card("BIC Score", f"{bic_val:.1f}", "Lower values are preferred", "📉", "#8C7A78"), unsafe_allow_html=True)
with c4:
    st.markdown(boutique_metric_card("AIC Score", f"{aic_val:.1f}", "Information loss indicator", "📐", "#C5A880"), unsafe_allow_html=True)

st.markdown("---")

# --- PANEL ROW 2: CRITERIA CURVE & UNCERTAINTY PLOTS ---
col_upper_left, col_upper_right = st.columns([1, 1])

# Left: GMM Model Information Criteria (AIC/BIC Curves)
with col_upper_left:
    with st.container(border=True):
        st.markdown("#### **Bayesian & Akaike Solver**")
        st.write("Calculates theoretical cluster fits. Lower metrics represent improved balance between complexity and accuracy.")
        
        @st.cache_data
        def calculate_criteria_curves(cov_type):
            aic_curve = []
            bic_curve = []
            k_range = list(range(2, 9))
            for k_test in k_range:
                gmm_test = GaussianMixture(n_components=k_test, covariance_type=cov_type, random_state=42)
                gmm_test.fit(X_scaled)
                aic_curve.append(gmm_test.aic(X_scaled))
                bic_curve.append(gmm_test.bic(X_scaled))
            return k_range, aic_curve, bic_curve

        k_range, aic_list, bic_list = calculate_criteria_curves(covariance_type)
        
        fig_criteria = go.Figure()
        fig_criteria.add_trace(go.Scatter(x=k_range, y=aic_list, mode='lines+markers', name="AIC", line=dict(color='#C4A484', width=2.5)))
        fig_criteria.add_trace(go.Scatter(x=k_range, y=bic_list, mode='lines+markers', name="BIC", line=dict(color='#4A3E3D', width=2.5)))
        
        # Draw dynamic line at active components choice
        fig_criteria.add_vline(x=k_val, line_dash="dash", line_color="#E11D48", line_width=1.5, annotation_text=f"Selected K ({k_val})")
        
        fig_criteria.update_layout(
            template="plotly_white",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300,
            xaxis=dict(gridcolor="#EFEFEF"),
            yaxis=dict(gridcolor="#EFEFEF"),
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_criteria, use_container_width=True)

# Right: Spatial Uncertainty Plot (Marker opacity mapped to prediction confidence)
with col_upper_right:
    with st.container(border=True):
        st.markdown("#### **Overlapping Soft Boundaries Visualizer**")
        st.write("Uncertain client positions are mapped with higher transparency, while core cluster members are solid.")
        
        # Mapped scatter where point opacity matches the max GMM probability
        fig_scatter = px.scatter(
            df_workspace, x='Annual Income (k$)', y='Spending Score (1-100)',
            color='Segment_Name',
            opacity=df_workspace['Probability'], # Opacity maps to dynamic classification probabilities
            color_discrete_sequence=px.colors.qualitative.Antique,
            hover_data=['Age', 'Probability']
        )
        fig_scatter.update_traces(marker=dict(size=12, line=dict(width=1, color='#FFFFFF')))
        fig_scatter.update_layout(
            template="plotly_white",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(gridcolor="#EFEFEF"),
            yaxis=dict(gridcolor="#EFEFEF"),
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# --- PANEL ROW 3: PROFILER & SOFT CLASSIFIER ---
st.markdown("---")
col_lower_left, col_lower_right = st.columns([1, 1])

# Left: Segment Profiles
with col_lower_left:
    with st.container(border=True):
        st.markdown("#### **Customer Segment Averages**")
        st.write("Mean demographics computed per GMM mixture group:")
        means_df = df_workspace.groupby('Segment_Name')[features].mean().reset_index()
        st.dataframe(
            means_df.style.background_gradient(cmap='YlOrBr', subset=features), 
            use_container_width=True
        )

# Right: Overlapping Classifier (Microscope Interface)
with col_lower_right:
    with st.container(border=True):
        st.markdown("#### **Client Overlap Probability Microscope**")
        st.write("Input single customer specs to compute their probability allocation across *all* components:")
        
        col_inp1, col_inp2, col_inp3 = st.columns(3)
        with col_inp1:
            age_in = st.number_input("Age", min_value=18, max_value=100, value=30)
        with col_inp2:
            income_in = st.number_input("Income (k$)", min_value=10, max_value=200, value=50)
        with col_inp3:
            score_in = st.number_input("Spending (1-100)", min_value=1, max_value=100, value=50)
            
        st.write("")
        calculate = st.button("Query Probability Map", type="primary", use_container_width=True)
        
        if calculate:
            # Scale Input
            input_vector = pd.DataFrame([[age_in, income_in, score_in]], columns=features)
            scaled_input = scaler.transform(input_vector)
            
            # Extract list of probabilities across components
            probs_vector = gmm.predict_proba(scaled_input)[0]
            max_assigned_cluster = np.argmax(probs_vector)
            max_p = probs_vector[max_assigned_cluster] * 100
            
            st.markdown(f"""
                <div class="prob-card">
                    <div class="prob-title">Classification Output</div>
                    <div class="prob-value">Primary Segment: Cluster {max_assigned_cluster} ({max_p:.1f}% Match)</div>
                    <hr style="border: 0; border-top: 1px solid #EAE6DF; margin: 12px 0;">
                    <div class="prob-desc">
                        This custom profile holds overlapping membership chances. 
                        Its statistical component allocation across all {k_val} mixture variables is presented below:
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            # Generate mini horizontal bar chart indicating soft cluster probabilities
            segment_labels = [f"Segment {i}" for i in range(k_val)]
            fig_bar = go.Figure(go.Bar(
                x=probs_vector * 100,
                y=segment_labels,
                orientation='h',
                marker_color='#C4A484',
                text=[f"{p*100:.1f}%" for p in probs_vector],
                textposition='auto'
            ))
            fig_bar.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(title="Probability (%)", range=[0, 105], gridcolor="#EFEFEF"),
                yaxis=dict(autorange="reversed"),
                height=180,
                margin=dict(t=5, b=5, l=10, r=10)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.markdown("""
                <div style="text-align: center; padding: 40px 10px; color: #8C7A78;">
                    <span style="font-size: 35px;">🔮</span>
                    <h5 style="margin-top: 10px; font-weight: 600;">Awaiting Query</h5>
                    <p style="font-size: 13px;">Input profile values and select 'Query Probability Map' to inspect cluster percentages.</p>
                </div>
            """, unsafe_allow_html=True)