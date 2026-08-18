import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Wine theme color constants
WINE_PRIMARY = "#722F37"
WINE_DARK = "#4A151D"
WINE_LIGHT = "#9E3D48"
WINE_GOLD = "#D4AF37"
COLOR_GOOD = "#2E7D32"
COLOR_NOT_GOOD = "#C62828"
BG_CARD = "#FFFFFF"

def plot_confusion_matrix(cm_data):
    """Interactive Plotly Confusion Matrix."""
    # cm_data = {'tn': 594, 'fp': 34, 'fn': 105, 'tp': 60}
    matrix = [
        [cm_data['tn'], cm_data['fp']],
        [cm_data['fn'], cm_data['tp']]
    ]
    
    text_labels = [
        [f"<b>True Negative (TN)</b><br>{cm_data['tn']} sampel<br>(94.6% spesifisitas)",
         f"<b>False Positive (FP)</b><br>{cm_data['fp']} sampel<br>(False Alarm)"],
        [f"<b>False Negative (FN)</b><br>{cm_data['fn']} sampel<br>(Missed Good)",
         f"<b>True Positive (TP)</b><br>{cm_data['tp']} sampel<br>(36.4% recall)"]
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=['Prediksi Not Good (0)', 'Prediksi Good (1)'],
        y=['Aktual Not Good (0)', 'Aktual Good (1)'],
        text=text_labels,
        texttemplate="%{text}",
        textfont={"size": 13, "family": "Plus Jakarta Sans"},
        colorscale=[[0, '#F4EAEB'], [0.2, '#D79BA3'], [1.0, '#722F37']],
        showscale=False
    ))
    
    fig.update_layout(
        title={"text": "<b>Confusion Matrix (Data Uji = 793 Sampel)</b>", "x": 0.5, "xanchor": "center"},
        xaxis_title="<b>Kelas Prediksi Model</b>",
        yaxis_title="<b>Kelas Aktual Sebenarnya</b>",
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_yaxes(autorange="reversed")
    return fig

def plot_roc_curve(roc_data, auc_score):
    """Interactive Plotly ROC Curve."""
    fpr = roc_data['fpr']
    tpr = roc_data['tpr']
    
    fig = go.Figure()
    
    # Baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='#888888', dash='dash', width=1.5),
        name='Random Guess (AUC = 0.5000)'
    ))
    
    # ROC Curve
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        line=dict(color=WINE_PRIMARY, width=3),
        name=f'Logistic Regression (AUC = {auc_score:.4f})',
        fill='tozeroy',
        fillcolor='rgba(114, 47, 55, 0.08)'
    ))
    
    fig.update_layout(
        title={"text": f"<b>Receiver Operating Characteristic (ROC-AUC = {auc_score:.4f})</b>", "x": 0.5, "xanchor": "center"},
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(x=0.45, y=0.15, bgcolor='rgba(255,255,255,0.85)', bordercolor='#E0D7D0', borderwidth=1),
        plot_bgcolor='#FAF8F5',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_xaxes(range=[0, 1], gridcolor='#E8DFD8')
    fig.update_yaxes(range=[0, 1.05], gridcolor='#E8DFD8')
    return fig

def plot_feature_importance(coef_list):
    """Plot horizontal bar chart of coefficients."""
    df_c = pd.DataFrame(coef_list).sort_values(by='coefficient', ascending=True)
    
    colors = [COLOR_GOOD if c > 0 else WINE_PRIMARY for c in df_c['coefficient']]
    
    fig = go.Figure(go.Bar(
        x=df_c['coefficient'],
        y=df_c['feature'],
        orientation='h',
        marker=dict(color=colors, line=dict(color='#4A151D', width=0.5)),
        text=[f"{c:+.4f}" for c in df_c['coefficient']],
        textposition='outside',
        textfont=dict(size=11, family="Plus Jakarta Sans")
    ))
    
    fig.add_vline(x=0, line_width=1, line_color="#201D1E")
    
    fig.update_layout(
        title={"text": "<b>Standardized Logistic Regression Coefficients (Log-Odds Impact per 1 SD)</b>", "x": 0.5, "xanchor": "center"},
        xaxis_title="Besaran Koefisien Terstandarisasi",
        yaxis_title="Fitur Fisikokimia",
        height=450,
        margin=dict(l=20, r=40, t=50, b=40),
        plot_bgcolor='#FAF8F5',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_xaxes(gridcolor='#E8DFD8')
    return fig

def plot_odds_ratios(coef_list):
    """Plot Odds Ratios with reference baseline at 1.0."""
    df_or = pd.DataFrame(coef_list).sort_values(by='odds_ratio', ascending=True)
    
    colors = [COLOR_GOOD if o >= 1.0 else WINE_PRIMARY for o in df_or['odds_ratio']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df_or['odds_ratio'],
        y=df_or['feature'],
        orientation='h',
        marker=dict(color=colors),
        text=[f"{o:.2f}x" for o in df_or['odds_ratio']],
        textposition='outside'
    ))
    
    fig.add_vline(x=1.0, line_dash='dash', line_color=WINE_GOLD, line_width=2,
                  annotation_text="Baseline (OR = 1.0)", annotation_position="top right")
    
    fig.update_layout(
        title={"text": "<b>Odds Ratio (Perubahan Peluang Kualitas Good per 1 SD)</b>", "x": 0.5, "xanchor": "center"},
        xaxis_title="Odds Ratio [exp(beta)]",
        yaxis_title="Fitur Fisikokimia",
        height=450,
        margin=dict(l=20, r=40, t=50, b=40),
        plot_bgcolor='#FAF8F5',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_xaxes(gridcolor='#E8DFD8')
    return fig

def plot_target_distribution(clean_df):
    """Bar and Donut chart of binary target distribution."""
    counts = clean_df['quality_label'].value_counts()
    
    fig = go.Figure()
    
    # Donut chart
    fig = go.Figure(data=[go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker=dict(colors=[WINE_PRIMARY, COLOR_GOOD], line=dict(color='#FFFFFF', width=2)),
        textinfo='label+percent',
        textfont=dict(size=13, family="Plus Jakarta Sans", color='#FFFFFF')
    )])
    
    fig.update_layout(
        title={"text": "<b>Proporsi Kelas Target (3.961 Observasi Bersih)</b>", "x": 0.5, "xanchor": "center"},
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E"),
        annotations=[dict(text="<b>Rasio ~3.8:1</b>", x=0.5, y=0.5, font_size=13, showarrow=False)]
    )
    return fig

def plot_quality_distribution(clean_df):
    """Bar chart of original quality scores (3 to 9)."""
    q_counts = clean_df['quality'].value_counts().sort_index()
    
    colors = [WINE_PRIMARY if q < 7 else COLOR_GOOD for q in q_counts.index]
    
    fig = go.Figure(go.Bar(
        x=[f"Skor {q}" for q in q_counts.index],
        y=q_counts.values,
        marker=dict(color=colors, line=dict(color='#333333', width=0.5)),
        text=[f"{v:,}<br>({v/len(clean_df)*100:.1f}%)" for v in q_counts.values],
        textposition='outside'
    ))
    
    fig.update_layout(
        title={"text": "<b>Distribusi Skor Sensori Kualitas Asli (Skala 3–9)</b>", "x": 0.5, "xanchor": "center"},
        xaxis_title="Skor Kualitas Sensori",
        yaxis_title="Jumlah Sampel",
        height=340,
        margin=dict(l=20, r=20, t=50, b=40),
        plot_bgcolor='#FAF8F5',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_yaxes(range=[0, max(q_counts.values) * 1.18], gridcolor='#E8DFD8')
    return fig

def plot_feature_distribution(clean_df, selected_feature):
    """Interactive Boxplot and Histogram for selected feature."""
    fig = px.box(
        clean_df,
        x='quality_label',
        y=selected_feature,
        color='quality_label',
        color_discrete_map={'Not Good': WINE_PRIMARY, 'Good': COLOR_GOOD},
        points="outliers",
        labels={'quality_label': 'Kategori Kualitas', selected_feature: selected_feature}
    )
    
    fig.update_layout(
        title={"text": f"<b>Distribusi {selected_feature.title()} Berdasarkan Kualitas Wine</b>", "x": 0.5, "xanchor": "center"},
        height=380,
        margin=dict(l=20, r=20, t=50, b=30),
        plot_bgcolor='#FAF8F5',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    fig.update_yaxes(gridcolor='#E8DFD8')
    return fig

def plot_correlation_heatmap(clean_df, feature_names):
    """Correlation Heatmap."""
    cols = feature_names + ['good_quality']
    corr = clean_df[cols].corr().round(2)
    
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-0.8,
        zmax=0.8,
        labels=dict(color="Korelasi Pearson")
    )
    
    fig.update_layout(
        title={"text": "<b>Matriks Korelasi Fitur Fisikokimia & Target</b>", "x": 0.5, "xanchor": "center"},
        height=520,
        margin=dict(l=20, r=20, t=50, b=30),
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_prediction_gauge(prob_good):
    """Confidence gauge for single prediction."""
    prob_pct = prob_good * 100
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={'suffix': "%", 'font': {'size': 32, 'color': '#201D1E', 'family': 'Cinzel'}},
        title={'text': "<b>Probabilitas Good Quality</b>", 'font': {'size': 14, 'family': 'Plus Jakarta Sans'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#4A151D"},
            'bar': {'color': COLOR_GOOD if prob_pct >= 50 else WINE_PRIMARY},
            'bgcolor': "#FAF8F5",
            'borderwidth': 2,
            'bordercolor': "#E0D7D0",
            'steps': [
                {'range': [0, 50], 'color': '#F7D9DC'},
                {'range': [50, 100], 'color': '#D3EBD5'}
            ],
            'threshold': {
                'line': {'color': WINE_GOLD, 'width': 3},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans")
    )
    return fig

def plot_sample_radar(input_dict, feature_stats, feature_names):
    """Radar chart comparing user wine profile against average Good and Not Good wines."""
    # Min-max normalize key features for radar chart display
    key_features = ['alcohol', 'pH', 'residual sugar', 'volatile acidity', 'chlorides', 'sulphates']
    
    user_vals = []
    for f in key_features:
        f_min = feature_stats[f]['min']
        f_max = feature_stats[f]['max']
        raw_val = input_dict[f]
        norm_val = (raw_val - f_min) / (f_max - f_min + 1e-9)
        user_vals.append(norm_val)
        
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=user_vals + [user_vals[0]],
        theta=key_features + [key_features[0]],
        fill='toself',
        name='Profil Sampel Anda',
        line=dict(color=WINE_GOLD, width=2.5),
        fillcolor='rgba(212, 175, 55, 0.25)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, 1]),
            bgcolor='#FAF8F5'
        ),
        title={"text": "<b>Radar Profil Fisikokimia Relatif (6 Parameter Kunci)</b>", "x": 0.5, "xanchor": "center"},
        height=320,
        margin=dict(l=40, r=40, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", size=11, color="#201D1E"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig
