import os
import streamlit as st
import pandas as pd
import numpy as np

# Import utility modules
from utils.data_loader import load_raw_dataset, load_clean_dataset, validate_dataframe
from utils.model_utils import (
    load_model_pipeline,
    load_model_metadata,
    predict_single,
    predict_batch
)
from utils.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
    plot_odds_ratios,
    plot_target_distribution,
    plot_quality_distribution,
    plot_feature_distribution,
    plot_correlation_heatmap,
    plot_prediction_gauge,
    plot_sample_radar
)

# -------------------------------------------------------------
# Streamlit Page Configuration
# -------------------------------------------------------------
st.set_page_config(
    page_title="WineSense — Wine Quality Classification",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom CSS
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Load metadata & data
try:
    metadata = load_model_metadata()
    feature_names = metadata["feature_names"]
    feature_stats = metadata["feature_stats"]
    dataset_stats = metadata["dataset_stats"]
    metrics = metadata["metrics"]
    cm_data = metadata["confusion_matrix"]
    coef_list = metadata["coefficients"]["features"]
    roc_data = metadata["roc_curve"]
except Exception as e:
    st.error(f"Gagal memuat metadata model: {e}")
    st.stop()

# -------------------------------------------------------------
# Sidebar Navigation
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🍷</div>
        <div class="sidebar-title">WineSense</div>
        <div class="sidebar-subtitle">Logistic Regression Classifier</div>
    </div>
    """, unsafe_allow_html=True)
    
    menu = st.radio(
        "Navigasi Aplikasi",
        [
            "🏠 Overview",
            "🧪 Predict Quality",
            "📂 Batch Prediction",
            "📊 Model Performance",
            "🔬 Feature Insights",
            "📈 Dataset Explorer",
            "ℹ️ About Project"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown(f"""
    <div style="font-size: 0.8rem; color: #C5A059; line-height: 1.6;">
        <b>Dataset:</b> White Wine Quality<br>
        <b>Model:</b> Logistic Regression<br>
        <b>Akurasi Test:</b> {metrics['accuracy']*100:.2f}%<br>
        <b>ROC-AUC:</b> {metrics['roc_auc']:.4f}
    </div>
    """, unsafe_allow_html=True)


# =============================================================
# PAGE 1: OVERVIEW
# =============================================================
if menu == "🏠 Overview":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">WineSense</h1>
        <p class="hero-subtitle">Sistem Klasifikasi Kualitas White Wine Berdasarkan Karakteristik Fisikokimia Menggunakan Logistic Regression</p>
        <span class="hero-tag">Machine Learning Screening Tool • Binary Classification</span>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Observasi</div>
            <div class="kpi-value">{dataset_stats['raw_rows']:,}</div>
            <div class="kpi-sub">{dataset_stats['clean_rows']:,} baris bersih unik</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Fitur Prediktor</div>
            <div class="kpi-value">{dataset_stats['features_count']}</div>
            <div class="kpi-sub">Variabel Uji Fisikokimia</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Model Algoritma</div>
            <div class="kpi-value" style="font-size: 1.4rem; padding: 6px 0;">Logistic Reg.</div>
            <div class="kpi-sub">StandardScaler Pipeline</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ROC-AUC Score</div>
            <div class="kpi-value">{metrics['roc_auc']:.4f}</div>
            <div class="kpi-sub">Akurasi: {metrics['accuracy']*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Story & Business Problem
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        st.markdown("""
        <div class="content-card">
            <h3 class="section-title">🎯 Latar Belakang & Motivasi Bisnis</h3>
            <p class="section-desc">
                Dalam industri pembuatan wine (*winemaking*), penilaian sensori oleh sommelier atau panel ahli rasa memerlukan biaya tinggi, bersifat subjektif, dan memiliki batas kapasitas sampel harian. Pertanyaan inti dalam beverage analytics adalah:
            </p>
            <blockquote style="border-left: 3px solid #722F37; padding-left: 12px; color: #4A151D; font-weight: 600; font-style: italic;">
                "Apakah parameter fisikokimia laboratorium dapat digunakan untuk memprediksi apakah suatu batch wine memiliki kualitas baik (Good Quality) atau tidak (Not Good Quality)?"
            </blockquote>
            <p class="section-desc">
                <b>WineSense</b> mengimplementasikan model <b>Logistic Regression</b> sebagai alat bantu penapisan awal (*early batch screening*). Sistem ini membantu kilang anggur memprioritaskan batch unggulan sebelum uji sensori formal, menghemat waktu serta menstandarkan parameter mutu produksi.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_right:
        st.markdown(f"""
        <div class="content-card">
            <h3 class="section-title">🏷️ Formulasi Target Klasifikasi</h3>
            <p class="section-desc">Skor sensori asli (skala 3–9) ditransformasikan menjadi target biner:</p>
            <div style="background: #FDF9F5; border: 1px solid #E8DFD8; border-radius: 8px; padding: 14px; margin-bottom: 12px;">
                <div style="color: #2E7D32; font-weight: 700;">✅ Good Quality (1): Skor Quality ≥ 7</div>
                <div style="font-size: 0.85rem; color: #555;">Wine kualitas superior ({dataset_stats['good_count']:,} sampel / {dataset_stats['good_pct']:.1f}%)</div>
            </div>
            <div style="background: #FDF9F5; border: 1px solid #E8DFD8; border-radius: 8px; padding: 14px;">
                <div style="color: #C62828; font-weight: 700;">❌ Not Good Quality (0): Skor Quality &lt; 7</div>
                <div style="font-size: 0.85rem; color: #555;">Wine standar/umum ({dataset_stats['not_good_count']:,} sampel / {dataset_stats['not_good_pct']:.1f}%)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 2: PREDICT QUALITY
# =============================================================
elif menu == "🧪 Predict Quality":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">🧪 Prediksi Kualitas Wine (Single Sample)</h2>
        <p class="section-desc">Masukkan nilai 11 parameter fisikokimia laboratorium untuk mengestimasi probabilitas kualitas wine.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Presets / Quick Sample Loader
    preset_col1, preset_col2, preset_col3 = st.columns([1, 1, 2])
    
    if "input_values" not in st.session_state:
        st.session_state.input_values = {f: feature_stats[f]["median"] for f in feature_names}
        
    with preset_col1:
        if st.button("✨ Contoh Wine Good"):
            # Typical high quality wine values from dataset
            st.session_state.input_values = {
                "fixed acidity": 6.8, "volatile acidity": 0.20, "citric acid": 0.36,
                "residual sugar": 6.5, "chlorides": 0.035, "free sulfur dioxide": 35.0,
                "total sulfur dioxide": 125.0, "density": 0.9912, "pH": 3.25,
                "sulphates": 0.55, "alcohol": 12.5
            }
            st.rerun()
            
    with preset_col2:
        if st.button("🔄 Reset ke Median"):
            st.session_state.input_values = {f: feature_stats[f]["median"] for f in feature_names}
            st.rerun()
            
    # Input Form
    with st.form("single_prediction_form"):
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        col_left, col_right = st.columns(2)
        
        form_inputs = {}
        
        with col_left:
            st.markdown("#### 🧪 Keasaman, Gula, & Garam")
            form_inputs["fixed acidity"] = st.number_input(
                "Fixed Acidity (g/dm³ tartaric acid)",
                min_value=float(feature_stats["fixed acidity"]["min"]),
                max_value=float(feature_stats["fixed acidity"]["max"]),
                value=float(st.session_state.input_values.get("fixed acidity", 6.8)),
                step=0.1,
                help="Asam non-volatil utama (tartarat)."
            )
            form_inputs["citric acid"] = st.number_input(
                "Citric Acid (g/dm³)",
                min_value=float(feature_stats["citric acid"]["min"]),
                max_value=float(feature_stats["citric acid"]["max"]),
                value=float(st.session_state.input_values.get("citric acid", 0.32)),
                step=0.01,
                help="Asam sitrat penambah kesegaran."
            )
            form_inputs["chlorides"] = st.number_input(
                "Chlorides (g/dm³ NaCl)",
                min_value=float(feature_stats["chlorides"]["min"]),
                max_value=float(feature_stats["chlorides"]["max"]),
                value=float(st.session_state.input_values.get("chlorides", 0.043)),
                step=0.001,
                format="%.3f",
                help="Kandungan garam dalam wine."
            )
            form_inputs["total sulfur dioxide"] = st.number_input(
                "Total Sulfur Dioxide (mg/dm³)",
                min_value=float(feature_stats["total sulfur dioxide"]["min"]),
                max_value=float(feature_stats["total sulfur dioxide"]["max"]),
                value=float(st.session_state.input_values.get("total sulfur dioxide", 134.0)),
                step=1.0,
                help="Total SO2 bebas dan terikat."
            )
            form_inputs["pH"] = st.number_input(
                "pH Level (Skala 0 - 14)",
                min_value=float(feature_stats["pH"]["min"]),
                max_value=float(feature_stats["pH"]["max"]),
                value=float(st.session_state.input_values.get("pH", 3.18)),
                step=0.01,
                help="Derajat keasaman wine."
            )
            form_inputs["alcohol"] = st.number_input(
                "Alcohol (% by volume)",
                min_value=float(feature_stats["alcohol"]["min"]),
                max_value=float(feature_stats["alcohol"]["max"]),
                value=float(st.session_state.input_values.get("alcohol", 10.4)),
                step=0.1,
                help="Kadar alkohol per volume."
            )
            
        with col_right:
            st.markdown("#### 🔬 Volatilitas, Sulfur, & Densitas")
            form_inputs["volatile acidity"] = st.number_input(
                "Volatile Acidity (g/dm³ acetic acid)",
                min_value=float(feature_stats["volatile acidity"]["min"]),
                max_value=float(feature_stats["volatile acidity"]["max"]),
                value=float(st.session_state.input_values.get("volatile acidity", 0.26)),
                step=0.01,
                help="Asam volatil (asam asetat) penyebab rasa cuka jika berlebih."
            )
            form_inputs["residual sugar"] = st.number_input(
                "Residual Sugar (g/dm³)",
                min_value=float(feature_stats["residual sugar"]["min"]),
                max_value=float(feature_stats["residual sugar"]["max"]),
                value=float(st.session_state.input_values.get("residual sugar", 5.2)),
                step=0.1,
                help="Gula alami sisa fermentasi."
            )
            form_inputs["free sulfur dioxide"] = st.number_input(
                "Free Sulfur Dioxide (mg/dm³)",
                min_value=float(feature_stats["free sulfur dioxide"]["min"]),
                max_value=float(feature_stats["free sulfur dioxide"]["max"]),
                value=float(st.session_state.input_values.get("free sulfur dioxide", 34.0)),
                step=1.0,
                help="SO2 bebas sebagai antioksidan."
            )
            form_inputs["density"] = st.number_input(
                "Density (g/cm³)",
                min_value=float(feature_stats["density"]["min"]),
                max_value=float(feature_stats["density"]["max"]),
                value=float(st.session_state.input_values.get("density", 0.9937)),
                step=0.0005,
                format="%.4f",
                help="Massa jenis wine."
            )
            form_inputs["sulphates"] = st.number_input(
                "Sulphates (g/dm³ potassium sulphate)",
                min_value=float(feature_stats["sulphates"]["min"]),
                max_value=float(feature_stats["sulphates"]["max"]),
                value=float(st.session_state.input_values.get("sulphates", 0.47)),
                step=0.01,
                help="Kalium sulfat pelindung kestabilan wine."
            )
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        btn_predict = st.form_submit_button("🍷 Analisis Kualitas Wine", use_container_width=True)
        
    if btn_predict:
        with st.spinner("Menghitung estimasi probabilitas Logistic Regression..."):
            result = predict_single(form_inputs, feature_names)
            
        # Display Result Card
        is_good = (result["prediction"] == 1)
        prob_good_pct = result["prob_good"] * 100
        prob_notgood_pct = result["prob_not_good"] * 100
        
        if is_good:
            st.markdown(f"""
            <div class="result-card-good">
                <div class="result-badge">Hasil Klasifikasi Model</div>
                <h2 class="result-title">🌟 GOOD QUALITY WINE</h2>
                <div class="result-probability">Probabilitas Kualitas Baik: {prob_good_pct:.1f}%</div>
                <p class="result-desc">
                    Berdasarkan parameter fisikokimia yang dimasukkan, sampel wine ini diprediksi memiliki karakteristik yang memenuhi standar <b>Good Quality (Skor Sensori ≥ 7)</b>.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-notgood">
                <div class="result-badge">Hasil Klasifikasi Model</div>
                <h2 class="result-title">🍇 NOT GOOD QUALITY (STANDAR)</h2>
                <div class="result-probability">Probabilitas Kualitas Standar: {prob_notgood_pct:.1f}% (Good: {prob_good_pct:.1f}%)</div>
                <p class="result-desc">
                    Sampel wine ini diprediksi tergolong ke dalam kategori <b>Not Good Quality (Skor Sensori &lt; 7)</b> dengan profil mutu meja atau komersial standar.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
        # Two-column visual detail
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.plotly_chart(plot_prediction_gauge(result["prob_good"]), use_container_width=True)
            
        with res_col2:
            st.plotly_chart(plot_sample_radar(form_inputs, feature_stats, feature_names), use_container_width=True)


# =============================================================
# PAGE 3: BATCH PREDICTION
# =============================================================
elif menu == "📂 Batch Prediction":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">📂 Prediksi Kualitas Massal (Batch Prediction)</h2>
        <p class="section-desc">Unggah file CSV berisi kumpulan observasi wine untuk melakukan penapisan kualitas secara otomatis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Download sample template
    sample_csv_path = os.path.join(os.path.dirname(__file__), "data", "sample_batch_test.csv")
    if os.path.exists(sample_csv_path):
        with open(sample_csv_path, "rb") as f:
            st.download_button(
                label="📥 Unduh Template / File Contoh Batch (CSV)",
                data=f,
                file_name="sample_wine_batch.csv",
                mime="text/csv"
            )
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Pilih file CSV data wine:",
        type=["csv"],
        help="Pastikan file CSV memuat 11 kolom fitur fisikokimia yang sesuai."
    )
    
    if uploaded_file is not None:
        try:
            # Try reading with comma or semicolon
            try:
                df_user = pd.read_csv(uploaded_file, sep=',')
                if len(df_user.columns) < 5:
                    uploaded_file.seek(0)
                    df_user = pd.read_csv(uploaded_file, sep=';')
            except Exception:
                uploaded_file.seek(0)
                df_user = pd.read_csv(uploaded_file, sep=';')
                
            st.markdown(f"**Data terbaca:** `{len(df_user):,}` baris dan `{len(df_user.columns)}` kolom.")
            
            # Validation
            is_valid, err_msg, df_clean = validate_dataframe(df_user, feature_names)
            
            if not is_valid:
                st.error(f"❌ Validasi Gagal: {err_msg}")
            else:
                st.success("✅ Validasi Skema Berhasil: Seluruh 11 kolom fisikokimia valid dan siap diproses.")
                
                with st.spinner("Memproses prediksi batch..."):
                    df_predictions = predict_batch(df_clean, feature_names)
                    
                total_batch = len(df_predictions)
                good_batch = int((df_predictions["prediction"] == 1).sum())
                not_good_batch = total_batch - good_batch
                avg_confidence = float(df_predictions["confidence_pct"].mean())
                
                # Batch KPI Cards
                b_col1, b_col2, b_col3, b_col4 = st.columns(4)
                with b_col1:
                    st.metric("Total Sampel Diproses", f"{total_batch:,}")
                with b_col2:
                    st.metric("Diprediksi Good", f"{good_batch} ({good_batch/total_batch*100:.1f}%)")
                with b_col3:
                    st.metric("Diprediksi Not Good", f"{not_good_batch} ({not_good_batch/total_batch*100:.1f}%)")
                with b_col4:
                    st.metric("Rata-rata Keyakinan", f"{avg_confidence:.1f}%")
                    
                st.markdown("### 📋 Tabel Hasil Prediksi Batch")
                st.dataframe(df_predictions, use_container_width=True)
                
                # CSV Download Button
                csv_bytes = df_predictions.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Unduh Hasil Prediksi (wine_quality_predictions.csv)",
                    data=csv_bytes,
                    file_name="wine_quality_predictions.csv",
                    mime="text/csv"
                )
        except Exception as ex:
            st.error(f"Terjadi kesalahan saat memproses file CSV: {ex}")


# =============================================================
# PAGE 4: MODEL PERFORMANCE
# =============================================================
elif menu == "📊 Model Performance":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">📊 Evaluasi Kinerja Model Logistic Regression</h2>
        <p class="section-desc">Evaluasi kuantitatif pada 793 observasi data testing (20% split) yang belum pernah dilihat model saat pelatihan.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 5 KPI Cards
    p1, p2, p3, p4, p5 = st.columns(5)
    with p1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Accuracy</div>
            <div class="kpi-value">{metrics['accuracy']*100:.2f}%</div>
            <div class="kpi-sub">Baseline: 79.19%</div>
        </div>
        """, unsafe_allow_html=True)
    with p2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Precision</div>
            <div class="kpi-value">{metrics['precision']*100:.2f}%</div>
            <div class="kpi-sub">Positif Good</div>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Recall</div>
            <div class="kpi-value">{metrics['recall']*100:.2f}%</div>
            <div class="kpi-sub">Sensitivitas Good</div>
        </div>
        """, unsafe_allow_html=True)
    with p4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">F1-Score</div>
            <div class="kpi-value">{metrics['f1_score']*100:.2f}%</div>
            <div class="kpi-sub">Harmonic Mean</div>
        </div>
        """, unsafe_allow_html=True)
    with p5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ROC-AUC</div>
            <div class="kpi-value">{metrics['roc_auc']:.4f}</div>
            <div class="kpi-sub">Daya Diskriminasi</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts: Confusion Matrix & ROC Curve
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_confusion_matrix(cm_data), use_container_width=True)
        st.markdown(f"""
        <div style="font-size: 0.85rem; color: #555; line-height: 1.5; padding: 8px 12px; background: #FFF; border-radius: 8px; border: 1px solid #E8DFD8;">
            <b>Analisis Error Matrix:</b>
            <ul>
                <li><b>True Negative ({cm_data['tn']}):</b> 94.6% wine biasa dikenali tepat.</li>
                <li><b>False Positive ({cm_data['fp']}):</b> Hanya 34 sampel false alarm.</li>
                <li><b>False Negative ({cm_data['fn']}):</b> 105 wine Good terlewat karena threshold default 0.5 pada data tidak seimbang.</li>
                <li><b>True Positive ({cm_data['tp']}):</b> 60 wine Good terdeteksi benar.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    with c_right:
        st.plotly_chart(plot_roc_curve(roc_data, metrics['roc_auc']), use_container_width=True)
        st.markdown(f"""
        <div style="font-size: 0.85rem; color: #555; line-height: 1.5; padding: 8px 12px; background: #FFF; border-radius: 8px; border: 1px solid #E8DFD8;">
            <b>Interpretasi ROC Curve:</b>
            <p>
                Nilai <b>ROC-AUC sebesar {metrics['roc_auc']:.4f}</b> membuktikan bahwa model memiliki kemampuan perangkingan probabilitas yang kuat dalam memisahkan wine berkualitas tinggi dari wine berkualitas standar.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 5: FEATURE INSIGHTS
# =============================================================
elif menu == "🔬 Feature Insights":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">🔬 Analisis Koefisien & Odds Ratio</h2>
        <p class="section-desc">Memahami faktor fisikokimia yang paling berasosiasi secara statistik dengan kualitas wine.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📊 Koefisien Model (Feature Importance)", "📈 Tabel Odds Ratio"])
    
    with tab1:
        st.plotly_chart(plot_feature_importance(coef_list), use_container_width=True)
        st.info("💡 **Catatan:** Karena semua fitur telah distandardisasi dengan StandardScaler, koefisien merepresentasikan perubahan log-odds untuk setiap kenaikan 1 standar deviasi (1 SD) dengan asumsi fitur lainnya tetap konstan.")
        
    with tab2:
        st.plotly_chart(plot_odds_ratios(coef_list), use_container_width=True)
        
        # Formatted Odds Ratio Table
        df_or_table = pd.DataFrame(coef_list)[["feature", "coefficient", "odds_ratio"]].copy()
        df_or_table.columns = ["Fitur Fisikokimia", "Koefisien Terstandarisasi", "Odds Ratio [exp(β)]"]
        df_or_table["Interpretasi Praktis"] = df_or_table["Odds Ratio [exp(β)]"].apply(
            lambda x: f"+{(x-1)*100:.1f}% odds lebih tinggi per 1 SD" if x >= 1.0 else f"-{(1-x)*100:.1f}% odds lebih rendah per 1 SD"
        )
        st.dataframe(df_or_table.round(4), use_container_width=True)
        
    st.markdown("### 🧪 Temuan Utama Karakteristik Fisikokimia")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        st.markdown("""
        <div class="content-card">
            <h4 style="color: #2E7D32; margin-top: 0;">🍯 Residual Sugar & Density</h4>
            <p style="font-size: 0.88rem; color: #555;">
                Dengan mengontrol densitas, kadar <b>residual sugar</b> memiliki Odds Ratio tertinggi (<b>2.72x</b>). Sementara <b>density</b> memiliki efek negatif terkuat (<b>0.25x</b>), menunjukkan wine yang lebih ringan dengan sisa gula seimbang sangat diapresiasi.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f_col2:
        st.markdown("""
        <div class="content-card">
            <h4 style="color: #722F37; margin-top: 0;">🍷 Alcohol & pH</h4>
            <p style="font-size: 0.88rem; color: #555;">
                Kadar <b>alcohol</b> yang lebih tinggi (+60.9% odds) dan nilai <b>pH</b> yang lebih seimbang (+69.1% odds) berkorelasi positif dengan penilaian sensori wine berkualitas superior.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f_col3:
        st.markdown("""
        <div class="content-card">
            <h4 style="color: #C62828; margin-top: 0;">⚠️ Volatile Acidity & Chlorides</h4>
            <p style="font-size: 0.88rem; color: #555;">
                Asam volatil (<b>volatile acidity</b>, -24.1% odds) dan kadar garam (<b>chlorides</b>, -31.5% odds) berasosiasi negatif dengan kualitas wine karena menimbulkan aroma cuka dan rasa asin.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 6: DATASET EXPLORER
# =============================================================
elif menu == "📈 Dataset Explorer":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">📈 Eksplorasi Dataset White Wine</h2>
        <p class="section-desc">Eksplorasi interaktif dataset White Wine Quality (Cortez et al., 2009) yang digunakan dalam pemodelan.</p>
    </div>
    """, unsafe_allow_html=True)
    
    df_clean = load_clean_dataset()
    
    # Filter Controls
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        quality_filter = st.multiselect(
            "Filter Kualitas Asli:",
            options=sorted(df_clean["quality"].unique()),
            default=sorted(df_clean["quality"].unique())
        )
    with exp_col2:
        target_filter = st.multiselect(
            "Filter Kategori Target:",
            options=["Good", "Not Good"],
            default=["Good", "Not Good"]
        )
    with exp_col3:
        alcohol_range = st.slider(
            "Rentang Kadar Alkohol (%):",
            min_value=float(df_clean["alcohol"].min()),
            max_value=float(df_clean["alcohol"].max()),
            value=(float(df_clean["alcohol"].min()), float(df_clean["alcohol"].max()))
        )
        
    filtered_df = df_clean[
        (df_clean["quality"].isin(quality_filter)) &
        (df_clean["quality_label"].isin(target_filter)) &
        (df_clean["alcohol"].between(alcohol_range[0], alcohol_range[1]))
    ]
    
    st.markdown(f"**Menampilkan `{len(filtered_df):,}` dari `{len(df_clean):,}` sampel data.**")
    st.dataframe(filtered_df, use_container_width=True)
    
    # Visualizations Tabs
    tab_dist, tab_box, tab_corr = st.tabs(["📊 Distribusi Target & Kualitas", "📦 Distribusi Fitur (Boxplot)", "🔥 Matriks Korelasi"])
    
    with tab_dist:
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.plotly_chart(plot_target_distribution(df_clean), use_container_width=True)
        with d_col2:
            st.plotly_chart(plot_quality_distribution(df_clean), use_container_width=True)
            
    with tab_box:
        selected_feat = st.selectbox("Pilih Fitur Fisikokimia untuk Dianalisis:", feature_names, index=10)
        st.plotly_chart(plot_feature_distribution(df_clean, selected_feat), use_container_width=True)
        
    with tab_corr:
        st.plotly_chart(plot_correlation_heatmap(df_clean, feature_names), use_container_width=True)


# =============================================================
# PAGE 7: ABOUT PROJECT
# =============================================================
elif menu == "ℹ️ About Project":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">ℹ️ Tentang Proyek & Metodologi</h2>
        <p class="section-desc">Dokumentasi alur pengembangan Machine Learning dari pengumpulan data hingga evaluasi hasil.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="content-card">
        <h3 style="color: #722F37; margin-top: 0;">🏛️ Alur 9 Tahapan Metodologi</h3>
        <p style="font-size: 0.95rem; color: #555;">Proyek ini dikembangkan secara sistematis mengikuti sembilan tahapan baku Data Science:</p>
        
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 16px;">
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>1. Mengumpulkan Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Dataset White Wine Cortez et al. (2009) via UCI Repository (4.898 baris).</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>2. Menelaah Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Analisis struktur, tipe data, statistik deskriptif, dan sebaran skor kualitas asli (3–9).</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>3. Memvalidasi Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Pemeriksaan missing values (0) dan deteksi 937 data duplikat (19.13%).</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>4. Menentukan Objek Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Pemilihan 11 fitur prediktor fisikokimia dan target awal quality.</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>5. Membersihkan Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Penghapusan duplikat menghasilkan 3.961 sampel unik bersih.</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>6. Mengkonstruksi Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Matriks korelasi antarfitur, pembentukan X, dan perancangan StandardScaler.</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>7. Menentukan Label Data</b><br>
                <span style="font-size: 0.85rem; color: #666;">Transformasi biner: quality ≥ 7 → Good (1), quality &lt; 7 → Not Good (0).</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>8. Membangun Model</b><br>
                <span style="font-size: 0.85rem; color: #666;">Train-Test Split 80/20 terstratifikasi dan training Logistic Regression (max_iter=1000).</span>
            </div>
            <div style="background: #FAF8F5; padding: 14px; border-radius: 8px; border-left: 4px solid #722F37;">
                <b>9. Mengevaluasi Hasil</b><br>
                <span style="font-size: 0.85rem; color: #666;">Akurasi 82.47%, ROC-AUC 0.8236, Confusion Matrix, dan Odds Ratio.</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="content-card">
        <h3 style="color: #722F37; margin-top: 0;">📚 Referensi & Sitasi Dataset</h3>
        <p style="font-size: 0.88rem; color: #555;">
            Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). <i>Modeling wine preferences by data mining from physicochemical properties</i>. 
            Decision Support Systems, 47(4), 547-553.
        </p>
        <hr style="border: 0; border-top: 1px solid #E8DFD8; margin: 16px 0;">
        <p style="font-size: 0.82rem; color: #888;">
            <b>Disclaimer:</b> Aplikasi WineSense dibangun sebagai media portofolio Data Science dan sistem penapisan mutu awal (*screening tool*), bukan sebagai pengganti mutlak uji sensori organoleptik oleh panel sommelier profesional.
        </p>
    </div>
    """, unsafe_allow_html=True)
