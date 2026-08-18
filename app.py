import os
import streamlit as st
import pandas as pd
import numpy as np

# Import utility modules
from utils.data_loader import load_raw_dataset, load_clean_dataset, validate_dataframe
from utils.product_data import DUMMY_WINE_PRODUCTS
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
# 1. Page Configuration (Wide Layout)
# -------------------------------------------------------------
st.set_page_config(
    page_title="Wine Quality Intelligence",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------------
# 2. Inject Custom Responsive CSS
# -------------------------------------------------------------
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# -------------------------------------------------------------
# 3. Load Model Metadata & Cached Assets
# -------------------------------------------------------------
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
# 4. Sidebar Navigation
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-brand-icon">🍷</div>
        <div class="sidebar-brand-title">Wine Intelligence</div>
        <div class="sidebar-brand-sub">Logistic Regression Classifier</div>
    </div>
    """, unsafe_allow_html=True)
    
    menu = st.radio(
        "Navigasi Aplikasi",
        [
            "▣ Overview",
            "✦ Predict Quality",
            "▤ Batch Prediction",
            "◈ Model Performance",
            "◆ Feature Insights",
            "▦ Dataset Explorer"
        ],
        index=0,
        label_visibility="collapsed"
    )
    
    st.markdown(f"""
    <div class="sidebar-info-card">
        <div style="font-weight: 700; color: #FFF; margin-bottom: 6px;">📋 Model Summary</div>
        <div>• <b>Dataset:</b> White Wine (Cortez et al.)</div>
        <div>• <b>Model:</b> Logistic Regression</div>
        <div>• <b>Accuracy:</b> {metrics['accuracy']*100:.2f}%</div>
        <div>• <b>ROC-AUC:</b> {metrics['roc_auc']:.4f}</div>
    </div>
    <div class="sidebar-creator-badge">
        Made by <b>Haidar Labib Izzakif</b>
    </div>
    """, unsafe_allow_html=True)


# =============================================================
# PAGE 1: OVERVIEW
# =============================================================
if menu == "▣ Overview":
    st.markdown("""
    <div class="hero-box">
        <div class="hero-eyebrow">WINE QUALITY INTELLIGENCE</div>
        <h1 class="hero-title">Wine Quality Intelligence</h1>
        <p class="hero-subtitle">
            Predict wine quality using physicochemical properties. An analytical quality-control screening system powered by a standardized <b>Logistic Regression</b> pipeline.
        </p>
        <div class="hero-badge-group">
            <span class="hero-badge">🔬 Binary Classification</span>
            <span class="hero-badge">⚖️ StandardScaler Pipeline</span>
            <span class="hero-badge">📊 Decision Support System</span>
            <span class="hero-badge">🍇 Vinho Verde Dataset</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 4 KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Dataset</div>
            <div class="kpi-value">{dataset_stats['raw_rows']:,}</div>
            <div class="kpi-sub">{dataset_stats['clean_rows']:,} observations (clean)</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Features</div>
            <div class="kpi-value">{dataset_stats['features_count']}</div>
            <div class="kpi-sub">Physicochemical Variables</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Model</div>
            <div class="kpi-value" style="font-size: 1.45rem; padding: 4px 0;">Logistic Reg.</div>
            <div class="kpi-sub">StandardScaler Pipeline</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ROC-AUC</div>
            <div class="kpi-value">{metrics['roc_auc']:.4f}</div>
            <div class="kpi-sub">Accuracy: {metrics['accuracy']*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Business Problem & Target Formulation
    col_left, col_right = st.columns([3, 2])
    
    with col_left:
        st.markdown("""
        <div class="custom-card">
            <h3 class="section-title">🎯 Latar Belakang & Motivasi Analitik</h3>
            <p class="section-desc">
                Penilaian sensori mutu wine oleh panel ahli sommelier membutuhkan biaya besar, waktu yang lama, dan memiliki batas kapasitas sampel. Pertanyaan analitik utama dalam industri <i>winemaking</i> adalah:
            </p>
            <blockquote style="border-left: 3px solid #5B1A2B; padding-left: 14px; margin: 14px 0; color: #380E1A; font-weight: 600; font-style: italic;">
                "Dapatkah uji laboratorium fisikokimia digunakan untuk menapis dan memprediksi apakah suatu batch wine tergolong kualitas unggul (Good Quality) atau standar (Not Good)?"
            </blockquote>
            <p class="section-desc">
                <b>Wine Intelligence</b> memanfaatkan model <b>Logistic Regression</b> sebagai alat penapisan awal (*early batch screening*). Kilang anggur dapat memprioritaskan batch wine dengan probabilitas tertinggi sebelum uji organoleptik formal dilakukan.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_right:
        st.markdown(f"""
        <div class="custom-card">
            <h3 class="section-title">🏷️ Formulasi Target Kualitas</h3>
            <p class="section-desc">Skor sensori asli (skala 3–9) dikonversi menjadi label biner:</p>
            <div style="background: #F4FAF5; border: 1px solid #C8E6C9; border-radius: 8px; padding: 12px; margin-bottom: 10px;">
                <div style="color: #2E7D32; font-weight: 700; font-size: 0.95rem;">✅ Good Quality (1): Skor Quality ≥ 7</div>
                <div style="font-size: 0.85rem; color: #555; margin-top: 2px;">Wine kualitas superior ({dataset_stats['good_count']:,} sampel / {dataset_stats['good_pct']:.1f}%)</div>
            </div>
            <div style="background: #FAF2F4; border: 1px solid #FFCDD2; border-radius: 8px; padding: 12px;">
                <div style="color: #C62828; font-weight: 700; font-size: 0.95rem;">❌ Not Good Quality (0): Skor Quality &lt; 7</div>
                <div style="font-size: 0.85rem; color: #555; margin-top: 2px;">Wine mutu standar ({dataset_stats['not_good_count']:,} sampel / {dataset_stats['not_good_pct']:.1f}%)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 2: PREDICT QUALITY (ENHANCED: DUMMY PRODUCTS + MANUAL)
# =============================================================
elif menu == "✦ Predict Quality":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">✦ Wine Quality Predictor</h2>
        <p class="section-desc">Pilih produk wine contoh atau masukkan parameter fisikokimia secara manual untuk mendapatkan estimasi probabilitas dan kelas kualitas.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Mode Selection: Choose Example Wine vs Enter Manually
    mode_selection = st.radio(
        "Pilih Cara Memasukkan Data:",
        ["🍷 Pilih Produk Contoh", "✍️ Input Manual"],
        horizontal=True,
        index=0
    )
    
    current_product_name = "Arafainat Wine"
    current_product_status = "Produk Dummy"
    current_product_category = "Premium"
    current_product_desc = ""
    
    if mode_selection == "🍷 Pilih Produk Contoh":
        col_sel, col_reset = st.columns([3, 1])
        with col_sel:
            selected_product_key = st.selectbox(
                "Pilih Produk Wine Contoh (Dummy):",
                options=list(DUMMY_WINE_PRODUCTS.keys()),
                index=0,
                help="Pilih produk dummy untuk mengisi parameter fisikokimia secara otomatis."
            )
        with col_reset:
            st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Reset Form"):
                st.session_state.pop("prediction_result", None)
                st.rerun()
                
        product_info = DUMMY_WINE_PRODUCTS[selected_product_key]
        current_product_name = product_info["name"]
        current_product_status = product_info["status"]
        current_product_category = product_info["category"]
        current_product_desc = product_info["description"]
        param_values = product_info["features"]
        
        # Product Info Card
        card_extra_class = "product-card-featured" if product_info.get("is_featured") else ""
        st.markdown(f"""
        <div class="product-card {card_extra_class}">
            <div class="product-card-title">🍷 {current_product_name}</div>
            <div class="product-badges">
                <span class="product-badge-dummy">{current_product_status}</span>
                <span class="product-badge-cat">{current_product_category}</span>
            </div>
            <p class="product-desc">{current_product_desc}</p>
            <div class="product-disclaimer">
                💡 <i>Semua nama produk dan karakteristik pada pilihan Produk Contoh merupakan data dummy yang dibuat untuk keperluan demonstrasi aplikasi.</i>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        # Input Manual Mode
        col_name, col_reset = st.columns([3, 1])
        with col_name:
            user_brand_input = st.text_input(
                "Nama Brand / Nama Wine:",
                value="Ara Wine",
                placeholder="Contoh: Arafainat Reserve, Vineyard Blanc, dsb.",
                help="Masukkan nama brand atau nama wine Anda sendiri. Nama ini hanya digunakan sebagai identitas pada hasil prediksi dan tidak menjadi input model."
            )
        with col_reset:
            st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Reset Form"):
                st.session_state.pop("prediction_result", None)
                st.rerun()
                
        current_product_name = user_brand_input.strip() if user_brand_input.strip() else "Custom Wine Sample"
        current_product_status = "Input Manual"
        current_product_category = "Custom"
        current_product_desc = "Parameter fisikokimia yang dimasukkan secara manual oleh pengguna."
        
        # Default parameter values from median
        param_values = {f: feature_stats[f]["median"] for f in feature_names}
        
    # Form Container
    with st.form("single_prediction_form"):
        st.markdown("""
        <div class="custom-card">
            <h4 style="margin-top: 0; color: #5B1A2B; font-family: 'Cinzel', serif;">Wine Characteristics</h4>
            <p style="font-size: 0.88rem; color: #6B6670; margin-bottom: 16px;">
                Parameter fisikokimia wine yang akan dievaluasi oleh pipeline Logistic Regression.
            </p>
        """, unsafe_allow_html=True)
        
        col_left, col_right = st.columns(2)
        form_inputs = {}
        
        with col_left:
            form_inputs["fixed acidity"] = st.number_input(
                "Fixed Acidity (g/dm³ tartaric acid)",
                min_value=float(feature_stats["fixed acidity"]["min"]),
                max_value=float(feature_stats["fixed acidity"]["max"]),
                value=float(param_values.get("fixed acidity", 6.8)),
                step=0.1,
                help="Asam non-volatil utama (asam tartarat)."
            )
            form_inputs["citric acid"] = st.number_input(
                "Citric Acid (g/dm³)",
                min_value=float(feature_stats["citric acid"]["min"]),
                max_value=float(feature_stats["citric acid"]["max"]),
                value=float(param_values.get("citric acid", 0.32)),
                step=0.01,
                help="Asam sitrat penambah kesegaran aroma wine."
            )
            form_inputs["chlorides"] = st.number_input(
                "Chlorides (g/dm³ NaCl)",
                min_value=float(feature_stats["chlorides"]["min"]),
                max_value=float(feature_stats["chlorides"]["max"]),
                value=float(param_values.get("chlorides", 0.043)),
                step=0.001,
                format="%.3f",
                help="Kandungan garam klorida dalam wine."
            )
            form_inputs["total sulfur dioxide"] = st.number_input(
                "Total Sulfur Dioxide (mg/dm³)",
                min_value=float(feature_stats["total sulfur dioxide"]["min"]),
                max_value=float(feature_stats["total sulfur dioxide"]["max"]),
                value=float(param_values.get("total sulfur dioxide", 134.0)),
                step=1.0,
                help="Total SO2 (bebas dan terikat)."
            )
            form_inputs["pH"] = st.number_input(
                "pH Level (0 - 14)",
                min_value=float(feature_stats["pH"]["min"]),
                max_value=float(feature_stats["pH"]["max"]),
                value=float(param_values.get("pH", 3.18)),
                step=0.01,
                help="Derajat keasaman larutan wine."
            )
            form_inputs["alcohol"] = st.number_input(
                "Alcohol (% by volume)",
                min_value=float(feature_stats["alcohol"]["min"]),
                max_value=float(feature_stats["alcohol"]["max"]),
                value=float(param_values.get("alcohol", 10.4)),
                step=0.1,
                help="Kadar alkohol dalam satuan persentase volume."
            )
            
        with col_right:
            form_inputs["volatile acidity"] = st.number_input(
                "Volatile Acidity (g/dm³ acetic acid)",
                min_value=float(feature_stats["volatile acidity"]["min"]),
                max_value=float(feature_stats["volatile acidity"]["max"]),
                value=float(param_values.get("volatile acidity", 0.26)),
                step=0.01,
                help="Asam asetat volatil yang dapat menyebabkan aroma cuka."
            )
            form_inputs["residual sugar"] = st.number_input(
                "Residual Sugar (g/dm³)",
                min_value=float(feature_stats["residual sugar"]["min"]),
                max_value=float(feature_stats["residual sugar"]["max"]),
                value=float(param_values.get("residual sugar", 5.2)),
                step=0.1,
                help="Gula alami sisa fermentasi ragi."
            )
            form_inputs["free sulfur dioxide"] = st.number_input(
                "Free Sulfur Dioxide (mg/dm³)",
                min_value=float(feature_stats["free sulfur dioxide"]["min"]),
                max_value=float(feature_stats["free sulfur dioxide"]["max"]),
                value=float(param_values.get("free sulfur dioxide", 34.0)),
                step=1.0,
                help="Bentuk SO2 bebas aktif sebagai antioksidan."
            )
            form_inputs["density"] = st.number_input(
                "Density (g/cm³)",
                min_value=float(feature_stats["density"]["min"]),
                max_value=float(feature_stats["density"]["max"]),
                value=float(param_values.get("density", 0.9937)),
                step=0.0005,
                format="%.4f",
                help="Massa jenis wine."
            )
            form_inputs["sulphates"] = st.number_input(
                "Sulphates (g/dm³ potassium sulphate)",
                min_value=float(feature_stats["sulphates"]["min"]),
                max_value=float(feature_stats["sulphates"]["max"]),
                value=float(param_values.get("sulphates", 0.47)),
                step=0.01,
                help="Aditif sulfat pelindung stabilitas mikrobial."
            )
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        btn_predict = st.form_submit_button("🍷 Analyze Wine", use_container_width=True)
        
    # Result Processing
    if btn_predict:
        with st.spinner("Analyzing wine physicochemical profile with Logistic Regression..."):
            # Only the 11 physicochemical features are passed into model
            raw_prediction = predict_single(form_inputs, feature_names)
            
        st.session_state.prediction_result = {
            "result": raw_prediction,
            "product_name": current_product_name,
            "product_status": current_product_status,
            "product_category": current_product_category,
            "form_inputs": form_inputs
        }

    # Render Result if available in session state
    if "prediction_result" in st.session_state:
        stored_data = st.session_state.prediction_result
        result = stored_data["result"]
        prod_name = stored_data["product_name"]
        prod_status = stored_data["product_status"]
        prod_cat = stored_data["product_category"]
        inputs = stored_data["form_inputs"]
        
        is_good = (result["prediction"] == 1)
        prob_good_pct = result["prob_good"] * 100
        prob_notgood_pct = result["prob_not_good"] * 100
        
        if is_good:
            st.markdown(f"""
            <div class="result-card-good">
                <div class="result-badge">{prod_status} • {prod_cat}</div>
                <h3 class="result-product-name">🍷 {prod_name.upper()}</h3>
                <div style="font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85; margin-bottom: 4px;">QUALITY ASSESSMENT</div>
                <h2 class="result-title">GOOD QUALITY</h2>
                <div class="result-confidence">{prob_good_pct:.1f}% Prediction Probability</div>
                <div class="result-meta-details">Model: Logistic Regression • Class: Good (1)</div>
                <p class="result-desc">
                    Wine ini diklasifikasikan sebagai <b>Good Quality</b> berdasarkan karakteristik fisikokimia yang dimasukkan. Profil senyawa memenuhi standar mutu superior (Skor Sensori ≥ 7).
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-notgood">
                <div class="result-badge">{prod_status} • {prod_cat}</div>
                <h3 class="result-product-name">🍷 {prod_name.upper()}</h3>
                <div style="font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85; margin-bottom: 4px;">QUALITY ASSESSMENT</div>
                <h2 class="result-title">NOT GOOD QUALITY</h2>
                <div class="result-confidence">{prob_notgood_pct:.1f}% Prediction Probability (Good: {prob_good_pct:.1f}%)</div>
                <div class="result-meta-details">Model: Logistic Regression • Class: Not Good (0)</div>
                <p class="result-desc">
                    Model mengklasifikasikan wine ini sebagai <b>Not Good Quality</b> berdasarkan karakteristik fisikokimia yang dimasukkan. Profil senyawa tergolong ke dalam mutu meja atau standar komersial (Skor Sensori &lt; 7).
                </p>
            </div>
            """, unsafe_allow_html=True)
            
        # Probability Split Bar
        st.markdown(f"""
        <div class="prob-bar-container">
            <div class="prob-bar-labels">
                <span style="color: #2E7D32;">Good Quality: {prob_good_pct:.1f}%</span>
                <span style="color: #C62828;">Not Good: {prob_notgood_pct:.1f}%</span>
            </div>
            <div class="prob-bar-track">
                <div class="prob-bar-fill" style="width: {prob_good_pct:.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Visual breakdown
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.plotly_chart(plot_prediction_gauge(result["prob_good"]), use_container_width=True)
        with r_col2:
            st.plotly_chart(plot_sample_radar(inputs, feature_stats, feature_names), use_container_width=True)
    else:
        # Empty State Card
        st.markdown("""
        <div class="empty-state-card">
            <div class="empty-state-icon">🍷</div>
            <div class="empty-state-title">Ready to analyze your wine?</div>
            <p class="empty-state-desc">
                Pilih salah satu <b>Produk Contoh (Dummy)</b> atau gunakan mode <b>Input Manual</b> di atas, lalu klik <b>"🍷 Analyze Wine"</b> untuk mendapatkan hasil evaluasi mutu dari model Logistic Regression.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 3: BATCH PREDICTION
# =============================================================
elif menu == "▤ Batch Prediction":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">▤ Batch Prediction</h2>
        <p class="section-desc">Unggah file dataset CSV untuk melakukan penapisan kualitas wine secara massal.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Download sample template
    sample_csv_path = os.path.join(os.path.dirname(__file__), "data", "sample_batch_test.csv")
    if os.path.exists(sample_csv_path):
        with open(sample_csv_path, "rb") as f:
            st.download_button(
                label="📥 Unduh Template Contoh Batch (CSV)",
                data=f,
                file_name="sample_wine_batch.csv",
                mime="text/csv"
            )
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload CSV dengan kolom fitur fisikokimia yang sesuai:",
        type=["csv"],
        help="Format file CSV harus memiliki 11 kolom fitur fisikokimia model."
    )
    
    if uploaded_file is not None:
        try:
            try:
                df_user = pd.read_csv(uploaded_file, sep=',')
                if len(df_user.columns) < 5:
                    uploaded_file.seek(0)
                    df_user = pd.read_csv(uploaded_file, sep=';')
            except Exception:
                uploaded_file.seek(0)
                df_user = pd.read_csv(uploaded_file, sep=';')
                
            st.info(f"📊 **File Terbaca:** `{len(df_user):,}` baris data dan `{len(df_user.columns)}` kolom.")
            
            # Validate
            is_valid, err_msg, df_clean = validate_dataframe(df_user, feature_names)
            
            if not is_valid:
                st.error(f"❌ Validasi Skema Gagal: {err_msg}")
            else:
                st.success("✅ Validasi Berhasil: Seluruh 11 kolom fisikokimia lengkap dan valid.")
                
                with st.spinner("Menghitung prediksi batch..."):
                    df_predictions = predict_batch(df_clean, feature_names)
                    
                total_batch = len(df_predictions)
                good_batch = int((df_predictions["prediction"] == 1).sum())
                not_good_batch = total_batch - good_batch
                avg_confidence = float(df_predictions["confidence_pct"].mean())
                
                # Summary Cards
                b_col1, b_col2, b_col3, b_col4 = st.columns(4)
                with b_col1:
                    st.metric("Total Predictions", f"{total_batch:,}")
                with b_col2:
                    st.metric("Good Quality", f"{good_batch} ({good_batch/total_batch*100:.1f}%)")
                with b_col3:
                    st.metric("Not Good", f"{not_good_batch} ({not_good_batch/total_batch*100:.1f}%)")
                with b_col4:
                    st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
                    
                st.markdown("### 📋 Prediction Results")
                st.dataframe(df_predictions, use_container_width=True, height=380)
                
                # Download Result
                csv_bytes = df_predictions.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Results (wine_quality_predictions.csv)",
                    data=csv_bytes,
                    file_name="wine_quality_predictions.csv",
                    mime="text/csv"
                )
        except Exception as ex:
            st.error(f"Terjadi kesalahan saat memproses file CSV: {ex}")


# =============================================================
# PAGE 4: MODEL PERFORMANCE
# =============================================================
elif menu == "◈ Model Performance":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">◈ Model Performance & Evaluation</h2>
        <p class="section-desc">Evaluasi kuantitatif model Logistic Regression pada 793 observasi data testing (20% split) yang belum pernah dilihat saat pelatihan.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 5 KPI Metric Cards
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
    
    # Confusion Matrix & ROC Curve Side by Side
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_confusion_matrix(cm_data), use_container_width=True)
        st.markdown(f"""
        <div class="custom-card" style="margin-top: 10px; font-size: 0.88rem; line-height: 1.6;">
            <b>Rincian Komponen Evaluasi:</b>
            <ul style="margin-bottom: 0; padding-left: 18px;">
                <li><b>True Negative (TN = {cm_data['tn']}):</b> 94.6% wine standar diklasifikasikan dengan benar (spesifisitas tinggi).</li>
                <li><b>False Positive (FP = {cm_data['fp']}):</b> Tingkat false alarm sangat rendah (hanya 34 sampel).</li>
                <li><b>False Negative (FN = {cm_data['fn']}):</b> 105 sampel Good terlewat akibat threshold 0.5 pada data imbalanced.</li>
                <li><b>True Positive (TP = {cm_data['tp']}):</b> 60 sampel Good berkualitas superior berhasil terdeteksi akurat.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    with c_right:
        st.plotly_chart(plot_roc_curve(roc_data, metrics['roc_auc']), use_container_width=True)
        st.markdown(f"""
        <div class="custom-card" style="margin-top: 10px; font-size: 0.88rem; line-height: 1.6;">
            <b>Interpretasi Receiver Operating Characteristic (ROC):</b>
            <p style="margin-bottom: 0;">
                Kurva ROC mengukur performa diskriminasi model pada berbagai variasi threshold. Nilai <b>ROC-AUC {metrics['roc_auc']:.4f}</b> membuktikan kapasitas pemeringkatan probabilitas Logistic Regression sangat handal untuk penapisan mutu wine.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 5: FEATURE INSIGHTS
# =============================================================
elif menu == "◆ Feature Insights":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">◆ Feature Insights & Model Interpretation</h2>
        <p class="section-desc">Which features are most associated with Good Quality wine?</p>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📊 Standardized Coefficients", "📈 Odds Ratio Table"])
    
    with tab1:
        st.plotly_chart(plot_feature_importance(coef_list), use_container_width=True)
        st.info("💡 **Catatan Standardisasi:** Seluruh fitur telah ditransformasikan menggunakan StandardScaler sehingga koefisien (β) merepresentasikan perubahan relatif pada log-odds untuk setiap kenaikan 1 standar deviasi (1 SD).")
        
    with tab2:
        st.plotly_chart(plot_odds_ratios(coef_list), use_container_width=True)
        
        # Odds Ratio Table with Full Width & High Legibility
        df_or_table = pd.DataFrame(coef_list)[["feature", "coefficient", "odds_ratio"]].copy()
        df_or_table.columns = ["Fitur Fisikokimia", "Koefisien Terstandarisasi (β)", "Odds Ratio [exp(β)]"]
        df_or_table["Interpretasi Praktis per 1 SD"] = df_or_table["Odds Ratio [exp(β)]"].apply(
            lambda x: f"+{(x-1)*100:.1f}% odds lebih tinggi per 1 SD" if x >= 1.0 else f"-{(1-x)*100:.1f}% odds lebih rendah per 1 SD"
        )
        st.markdown("#### 📋 Tabel Ringkasan Nilai Odds Ratio")
        st.dataframe(df_or_table.round(4), use_container_width=True, height=420)
        
    st.markdown("### 🧪 Temuan Utama Karakteristik Fisikokimia")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #2E7D32; margin-top: 0;">🍯 Residual Sugar & Density</h4>
            <p style="font-size: 0.88rem; color: #555; line-height: 1.5;">
                Dengan mengontrol densitas, <b>residual sugar</b> memiliki Odds Ratio tertinggi (<b>2.72x</b>). Sebaliknya, <b>density</b> memiliki efek negatif terkuat (<b>0.25x</b>), membuktikan wine yang bertekstur ringan dengan sisa gula seimbang sangat diapresiasi.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f_col2:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #5B1A2B; margin-top: 0;">🍷 Alcohol & pH</h4>
            <p style="font-size: 0.88rem; color: #555; line-height: 1.5;">
                Kadar <b>alcohol</b> yang lebih tinggi (+60.9% odds) dan nilai <b>pH</b> seimbang (+69.1% odds) berkorelasi positif kuat terhadap penilaian sensori panel sommelier.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f_col3:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #C62828; margin-top: 0;">⚠️ Volatile Acidity & Chlorides</h4>
            <p style="font-size: 0.88rem; color: #555; line-height: 1.5;">
                Asam volatil (<b>volatile acidity</b>, -24.1% odds) dan garam klorida (<b>chlorides</b>, -31.5% odds) berasosiasi negatif dengan kualitas karena dapat menimbulkan rasa cuka dan asin.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 6: DATASET EXPLORER
# =============================================================
elif menu == "▦ Dataset Explorer":
    st.markdown("""
    <div class="section-header">
        <h2 class="section-title">▦ Dataset Explorer</h2>
        <p class="section-desc">Eksplorasi interaktif dataset White Wine Quality (Cortez et al., 2009) yang digunakan dalam pemodelan.</p>
    </div>
    """, unsafe_allow_html=True)
    
    df_clean = load_clean_dataset()
    
    # Dataset Overview Cards
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Total Rows", f"{len(df_clean):,}")
    with d2:
        st.metric("Total Columns", f"{len(df_clean.columns)}")
    with d3:
        st.metric("Good Samples", f"{(df_clean['good_quality']==1).sum():,} ({dataset_stats['good_pct']:.1f}%)")
    with d4:
        st.metric("Not Good Samples", f"{(df_clean['good_quality']==0).sum():,} ({dataset_stats['not_good_pct']:.1f}%)")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Filters
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        quality_filter = st.multiselect(
            "Filter Quality Score:",
            options=sorted(df_clean["quality"].unique()),
            default=sorted(df_clean["quality"].unique())
        )
    with exp_col2:
        target_filter = st.multiselect(
            "Filter Target Category:",
            options=["Good", "Not Good"],
            default=["Good", "Not Good"]
        )
    with exp_col3:
        alcohol_range = st.slider(
            "Alcohol Range (% vol):",
            min_value=float(df_clean["alcohol"].min()),
            max_value=float(df_clean["alcohol"].max()),
            value=(float(df_clean["alcohol"].min()), float(df_clean["alcohol"].max()))
        )
        
    filtered_df = df_clean[
        (df_clean["quality"].isin(quality_filter)) &
        (df_clean["quality_label"].isin(target_filter)) &
        (df_clean["alcohol"].between(alcohol_range[0], alcohol_range[1]))
    ]
    
    st.markdown(f"**Menampilkan `{len(filtered_df):,}` dari `{len(df_clean):,}` observasi data.**")
    st.dataframe(filtered_df, use_container_width=True, height=360)
    
    # Visualizations Tabs
    tab_dist, tab_box, tab_corr = st.tabs(["📊 Target & Quality Distribution", "📦 Feature Distribution (Boxplot)", "🔥 Correlation Heatmap"])
    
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
# FOOTER (ACROSS ALL PAGES)
# =============================================================
st.markdown("""
<div class="app-footer">
    <p class="footer-author">Dibuat oleh : Haidar Labib Izzakif 202210715174</p>
    <p class="footer-meta">Wine Quality Intelligence • Logistic Regression Machine Learning System</p>
</div>
""", unsafe_allow_html=True)
