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
    """
    High-clarity, high-contrast Plotly Confusion Matrix Heatmap.
    Features large centered numbers, distinct axis labels, and a visible colorbar.
    """
    # cm_data = {'tn': 594, 'fp': 34, 'fn': 105, 'tp': 60}
    matrix = [
        [cm_data['tn'], cm_data['fp']],
        [cm_data['fn'], cm_data['tp']]
    ]
    
    # Custom HTML formatting with large numbers and clear class descriptions
    text_labels = [
        [f"<span style='font-size: 26px; font-weight: 800;'>{cm_data['tn']}</span><br><span style='font-size: 13px; font-weight: 600;'>True Negative (TN)<br>Aktual: Not Good → Prediksi: Not Good</span>",
         f"<span style='font-size: 26px; font-weight: 800;'>{cm_data['fp']}</span><br><span style='font-size: 13px; font-weight: 600;'>False Positive (FP)<br>Aktual: Not Good → Prediksi: Good</span>"],
        [f"<span style='font-size: 26px; font-weight: 800;'>{cm_data['fn']}</span><br><span style='font-size: 13px; font-weight: 600;'>False Negative (FN)<br>Aktual: Good → Prediksi: Not Good</span>",
         f"<span style='font-size: 26px; font-weight: 800;'>{cm_data['tp']}</span><br><span style='font-size: 13px; font-weight: 600;'>True Positive (TP)<br>Aktual: Good → Prediksi: Good</span>"]
    ]
    
    # Elegant, high-contrast wine-themed colorscale
    colorscale = [
        [0.0, '#FBF5F6'],
        [0.08, '#ECCBD0'],
        [0.25, '#D68C98'],
        [0.60, '#9E3D48'],
        [1.0, '#4A151D']
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=['Predicted: Not Good (0)', 'Predicted: Good (1)'],
        y=['Actual: Not Good (0)', 'Actual: Good (1)'],
        text=text_labels,
        texttemplate="%{text}",
        textfont={"family": "Plus Jakarta Sans", "color": "#1E1B1B"},
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(
            title=dict(text="<b>Jumlah Sampel</b>", font=dict(size=12, family="Plus Jakarta Sans")),
            tickfont=dict(size=11, family="Plus Jakarta Sans"),
            thickness=16,
            len=0.9
        ),
        hoverongaps=False,
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>Jumlah: %{z} sampel<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            "text": "<b>Confusion Matrix</b><br><span style='font-size: 13px; color: #666;'>Evaluasi Klasifikasi pada Data Testing (793 Sampel)</span>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 18, "family": "Plus Jakarta Sans", "color": "#201D1E"}
        },
        xaxis=dict(
            title=dict(text="<b>Predicted Class (Hasil Prediksi Model)</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=13, family="Plus Jakarta Sans", color="#201D1E"),
            side="bottom"
        ),
        yaxis=dict(
            title=dict(text="<b>Actual Class (Kelas Sebenarnya)</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=13, family="Plus Jakarta Sans", color="#201D1E"),
            autorange="reversed"
        ),
        height=450,
        margin=dict(l=60, r=40, t=70, b=60),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_roc_curve(roc_data, auc_score):
    """Interactive Plotly ROC Curve with crisp resolution."""
    fpr = roc_data['fpr']
    tpr = roc_data['tpr']
    
    fig = go.Figure()
    
    # Baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='#888888', dash='dash', width=2),
        name='Random Guess (AUC = 0.5000)'
    ))
    
    # ROC Curve
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        line=dict(color=WINE_PRIMARY, width=3.5),
        name=f'Logistic Regression (AUC = {auc_score:.4f})',
        fill='tozeroy',
        fillcolor='rgba(114, 47, 55, 0.12)',
        hovertemplate="FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            "text": f"<b>Receiver Operating Characteristic (ROC Curve)</b><br><span style='font-size: 13px; color: #666;'>Skor ROC-AUC: <b>{auc_score:.4f}</b> (Daya Diskriminasi Tinggi)</span>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 18, "family": "Plus Jakarta Sans", "color": "#201D1E"}
        },
        xaxis=dict(
            title=dict(text="<b>False Positive Rate (1 - Specificity)</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans"),
            range=[0, 1],
            gridcolor='#E8DFD8'
        ),
        yaxis=dict(
            title=dict(text="<b>True Positive Rate (Sensitivity / Recall)</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans"),
            range=[0, 1.05],
            gridcolor='#E8DFD8'
        ),
        height=450,
        margin=dict(l=60, r=40, t=70, b=60),
        legend=dict(x=0.42, y=0.15, bgcolor='rgba(255,255,255,0.95)', bordercolor='#E0D7D0', borderwidth=1, font=dict(size=12)),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_feature_importance(coef_list):
    """Plot horizontal bar chart of coefficients with high readability."""
    df_c = pd.DataFrame(coef_list).sort_values(by='coefficient', ascending=True)
    
    colors = [COLOR_GOOD if c > 0 else WINE_PRIMARY for c in df_c['coefficient']]
    
    fig = go.Figure(go.Bar(
        x=df_c['coefficient'],
        y=df_c['feature'],
        orientation='h',
        marker=dict(color=colors, line=dict(color='#333333', width=0.8)),
        text=[f" <b>{c:+.4f}</b>" for c in df_c['coefficient']],
        textposition='outside',
        textfont=dict(size=12, family="Plus Jakarta Sans", color="#201D1E"),
        hovertemplate="<b>%{y}</b><br>Koefisien: %{x:.4f}<extra></extra>"
    ))
    
    fig.add_vline(x=0, line_width=1.5, line_color="#201D1E")
    
    fig.update_layout(
        title={
            "text": "<b>Standardized Logistic Regression Coefficients (Feature Importance)</b><br><span style='font-size: 13px; color: #666;'>Pengaruh Relatif terhadap Log-Odds Kualitas Good per 1 Standar Deviasi</span>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 17, "family": "Plus Jakarta Sans", "color": "#201D1E"}
        },
        xaxis=dict(
            title=dict(text="<b>Besaran Koefisien Terstandarisasi</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans"),
            gridcolor='#E8DFD8'
        ),
        yaxis=dict(
            title=dict(text="<b>Fitur Fisikokimia</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans")
        ),
        height=500,
        margin=dict(l=40, r=60, t=70, b=50),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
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
        marker=dict(color=colors, line=dict(color='#333333', width=0.8)),
        text=[f" <b>{o:.2f}x</b>" for o in df_or['odds_ratio']],
        textposition='outside',
        textfont=dict(size=12, family="Plus Jakarta Sans", color="#201D1E"),
        hovertemplate="<b>%{y}</b><br>Odds Ratio: %{x:.4f}<extra></extra>"
    ))
    
    fig.add_vline(x=1.0, line_dash='dash', line_color=WINE_GOLD, line_width=2.5,
                  annotation_text="<b>Baseline Netral (OR = 1.0)</b>", annotation_position="top right",
                  annotation_font=dict(size=11, color="#4A151D", family="Plus Jakarta Sans"))
    
    fig.update_layout(
        title={
            "text": "<b>Odds Ratio [exp(β)] per 1 Standar Deviasi</b><br><span style='font-size: 13px; color: #666;'>Nilai > 1.0 meningkatkan peluang Good; Nilai < 1.0 menurunkan peluang Good</span>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 17, "family": "Plus Jakarta Sans", "color": "#201D1E"}
        },
        xaxis=dict(
            title=dict(text="<b>Odds Ratio (Perubahan Multiplikatif Odds)</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans"),
            gridcolor='#E8DFD8'
        ),
        yaxis=dict(
            title=dict(text="<b>Fitur Fisikokimia</b>", font=dict(size=13, family="Plus Jakarta Sans")),
            tickfont=dict(size=12, family="Plus Jakarta Sans")
        ),
        height=500,
        margin=dict(l=40, r=60, t=70, b=50),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_target_distribution(clean_df):
    """Donut chart of binary target distribution."""
    counts = clean_df['quality_label'].value_counts()
    
    fig = go.Figure(data=[go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.55,
        marker=dict(colors=[WINE_PRIMARY, COLOR_GOOD], line=dict(color='#FFFFFF', width=2.5)),
        textinfo='label+value+percent',
        textfont=dict(size=14, family="Plus Jakarta Sans", color='#FFFFFF'),
        hovertemplate="<b>%{label}</b><br>Jumlah: %{value:,} sampel<br>Persentase: %{percent}<extra></extra>"
    )])
    
    fig.update_layout(
        title={"text": "<b>Proporsi Kelas Target Biner (3.961 Sampel Bersih)</b>", "x": 0.5, "xanchor": "center", "font": {"size": 16}},
        height=360,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E"),
        annotations=[dict(text="<b>Rasio ~3.8 : 1<br>(Imbalance)</b>", x=0.5, y=0.5, font_size=13, showarrow=False, font_family="Plus Jakarta Sans")]
    )
    return fig

def plot_quality_distribution(clean_df):
    """Bar chart of original quality scores (3 to 9)."""
    q_counts = clean_df['quality'].value_counts().sort_index()
    
    colors = [WINE_PRIMARY if q < 7 else COLOR_GOOD for q in q_counts.index]
    
    fig = go.Figure(go.Bar(
        x=[f"Skor {q}" for q in q_counts.index],
        y=q_counts.values,
        marker=dict(color=colors, line=dict(color='#333333', width=0.8)),
        text=[f"<b>{v:,}</b><br>({v/len(clean_df)*100:.1f}%)" for v in q_counts.values],
        textposition='outside',
        textfont=dict(size=12, family="Plus Jakarta Sans"),
        hovertemplate="<b>%{x}</b><br>Jumlah: %{y:,} sampel<extra></extra>"
    ))
    
    fig.update_layout(
        title={"text": "<b>Distribusi Skor Sensori Kualitas Asli (Skala 3–9)</b>", "x": 0.5, "xanchor": "center", "font": {"size": 16}},
        xaxis=dict(title=dict(text="<b>Skor Kualitas Sensori Panel Ahli</b>", font=dict(size=13)), tickfont=dict(size=12)),
        yaxis=dict(title=dict(text="<b>Jumlah Observasi</b>", font=dict(size=13)), tickfont=dict(size=12), range=[0, max(q_counts.values) * 1.2], gridcolor='#E8DFD8'),
        height=360,
        margin=dict(l=40, r=30, t=50, b=40),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_feature_distribution(clean_df, selected_feature):
    """Interactive Boxplot for selected feature with generous display."""
    fig = px.box(
        clean_df,
        x='quality_label',
        y=selected_feature,
        color='quality_label',
        color_discrete_map={'Not Good': WINE_PRIMARY, 'Good': COLOR_GOOD},
        points="outliers",
        labels={'quality_label': 'Kategori Kualitas', selected_feature: selected_feature.title()}
    )
    
    fig.update_layout(
        title={"text": f"<b>Distribusi {selected_feature.title()} Berdasarkan Kualitas Wine</b>", "x": 0.5, "xanchor": "center", "font": {"size": 16}},
        xaxis=dict(title=dict(text="<b>Kategori Kualitas</b>", font=dict(size=13)), tickfont=dict(size=13)),
        yaxis=dict(title=dict(text=f"<b>{selected_feature.title()}</b>", font=dict(size=13)), tickfont=dict(size=12), gridcolor='#E8DFD8'),
        height=420,
        margin=dict(l=40, r=30, t=60, b=40),
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        font=dict(family="Plus Jakarta Sans", color="#201D1E")
    )
    return fig

def plot_correlation_heatmap(clean_df, feature_names):
    """Correlation Heatmap with clear font and colorbar."""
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
        title={"text": "<b>Matriks Korelasi Pearson (Fitur Fisikokimia & Target)</b>", "x": 0.5, "xanchor": "center", "font": {"size": 17}},
        height=580,
        margin=dict(l=40, r=40, t=60, b=40),
        font=dict(family="Plus Jakarta Sans", size=11, color="#201D1E")
    )
    return fig

def plot_prediction_gauge(prob_good):
    """Confidence gauge for single prediction."""
    prob_pct = prob_good * 100
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={'suffix': "%", 'font': {'size': 36, 'color': '#201D1E', 'family': 'Cinzel'}},
        title={'text': "<b>Probabilitas Good Quality</b>", 'font': {'size': 15, 'family': 'Plus Jakarta Sans'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1.5, 'tickcolor': "#4A151D", 'tickfont': {'size': 11}},
            'bar': {'color': COLOR_GOOD if prob_pct >= 50 else WINE_PRIMARY, 'thickness': 0.3},
            'bgcolor': "#FAF8F5",
            'borderwidth': 2,
            'bordercolor': "#E0D7D0",
            'steps': [
                {'range': [0, 50], 'color': '#FCECEE'},
                {'range': [50, 100], 'color': '#E4F4E6'}
            ],
            'threshold': {
                'line': {'color': WINE_GOLD, 'width': 3.5},
                'thickness': 0.85,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=260,
        margin=dict(l=30, r=30, t=40, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans")
    )
    return fig

def plot_sample_radar(input_dict, feature_stats, feature_names):
    """Radar chart comparing user wine profile against bounds."""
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
        line=dict(color=WINE_GOLD, width=3),
        fillcolor='rgba(212, 175, 55, 0.30)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, 1]),
            bgcolor='#FFFFFF'
        ),
        title={"text": "<b>Radar Profil Fisikokimia Relatif (6 Parameter Kunci)</b>", "x": 0.5, "xanchor": "center", "font": {"size": 15}},
        height=320,
        margin=dict(l=50, r=50, t=50, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", size=12, color="#201D1E"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
    )
    return fig
