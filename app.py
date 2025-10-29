import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import shap

st.set_page_config(layout="wide", page_title="Reservoir Sensitivity Dashboard")

@st.cache_data
def load_data():
    return pd.read_csv('spe_style_simulation_data.csv')

df = load_data()

st.title('Reservoir Simulation Sensitivity Dashboard (SPE-style)')
st.markdown('Explore correlations, PCA, and SHAP-based rankings that show which inputs most affect recovery factor.')

tab1, tab2, tab3 = st.tabs(['Correlation', 'PCA', 'SHAP'])

with tab1:
    st.header('Correlation matrix (inputs & outputs)')
    corr = df.corr()
    st.dataframe(corr.round(2))
    st.pyplot(plt.figure(figsize=(8,6)))
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax)
    st.pyplot(fig)

with tab2:
    st.header('PCA: feature contributions and 2D scatter')
    features = ['porosity','permeability_mD','net_pay_m','initial_pressure_psi','oil_viscosity_cp','water_saturation_init','water_cut_init','GOR_scf_stb','heterogeneity_index']
    X = df[features]
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(8,6))
    sc = ax.scatter(pcs[:,0], pcs[:,1], c=df['recovery_factor'], cmap='viridis', s=30)
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    ax.set_title('PCA scatter (colored by recovery_factor)')
    st.pyplot(fig)
    st.markdown('**PCA loadings (PC1, PC2)**')
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=['PC1','PC2'])
    st.dataframe(loadings.round(3))

with tab3:
    st.header('SHAP feature importance (Random Forest)')
    st.markdown('Training a RandomForest (200 trees). This may take a few seconds.')
    features = ['porosity','permeability_mD','net_pay_m','initial_pressure_psi','oil_viscosity_cp','water_saturation_init','water_cut_init','GOR_scf_stb','heterogeneity_index']
    X = df[features]; y = df['recovery_factor']
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X, y)
    explainer = shap.Explainer(rf, X)
    shap_values = explainer(X)
    st.pyplot(shap.plots.bar(shap_values, show=False))
    st.pyplot(shap.summary_plot(shap_values, X, show=False))
    st.markdown('Use the notebook `sensitivity_analysis.ipynb` for more detailed SHAP dependence plots.')



# --- Time-series animated tab using Plotly ---

with st.expander('Production Time-Series (interactive animation — use play/pause below)'):

    st.header('Animated Production Time-Series')
    ts = pd.read_csv('spe_style_timeseries.csv')

    run_options = sorted(ts['run_id'].unique().tolist())
    selected = st.multiselect('Select run_id(s) to animate', options=run_options, default=run_options[:3])

    if selected:
        sub = ts[ts['run_id'].isin(selected)].copy()

        import plotly.express as px

        # Animated Pressure vs Time
        fig_p = px.line(sub, x='time_days', y='pressure_psi', color=sub['run_id'].astype(str),
                        animation_frame='time_days',
                        labels={'time_days': 'Time (days)', 'pressure_psi': 'Pressure (psi)', 'color': 'Run ID'},
                        title='Animated Pressure vs Time')
        fig_p.update_layout(updatemenus=[{
            'type': 'buttons',
            'showactive': False,
            'buttons': [
                {'label': 'Play', 'method': 'animate', 'args': [None, {'frame': {'duration': 200, 'redraw': True}, 'fromcurrent': True}]},
                {'label': 'Pause', 'method': 'animate', 'args': [[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}]}
            ]
        }])
        st.plotly_chart(fig_p, use_container_width=True)

        # Animated Water Saturation vs Time
        fig_sw = px.line(sub, x='time_days', y='water_saturation', color=sub['run_id'].astype(str),
                         animation_frame='time_days',
                         labels={'time_days': 'Time (days)', 'water_saturation': 'Water Saturation', 'color': 'Run ID'},
                         title='Animated Water Saturation vs Time')
        fig_sw.update_layout(updatemenus=fig_p.layout.updatemenus)
        st.plotly_chart(fig_sw, use_container_width=True)

        # Animated Recovery Factor vs Time
        fig_rf = px.line(sub, x='time_days', y='recovery_factor_t', color=sub['run_id'].astype(str),
                         animation_frame='time_days',
                         labels={'time_days': 'Time (days)', 'recovery_factor_t': 'Recovery Factor', 'color': 'Run ID'},
                         title='Animated Recovery Factor vs Time')
        fig_rf.update_layout(updatemenus=fig_p.layout.updatemenus)
        st.plotly_chart(fig_rf, use_container_width=True)
