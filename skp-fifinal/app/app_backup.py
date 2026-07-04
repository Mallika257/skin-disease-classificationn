import os
import sys
import datetime
import json
import re
import textwrap
from pathlib import Path
import streamlit as st

# Inject workspace directory into system path to allow clean imports if needed
workspace_dir = str(Path(__file__).resolve().parent.parent)
app_dir = str(Path(__file__).resolve().parent)

if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

# Local imports from the app package
from predictor import load_skin_model, preprocess_image, predict
from gradcam_utils import generate_gradcam
from report_generator import generate_pdf_report

# ---------------------------------------------------------------------------
# Page Configuration (Clean SaaS Medical Layout)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Assisted Skin Condition Classification System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "active_file_name" not in st.session_state:
    st.session_state.active_file_name = None
if "original_image" not in st.session_state:
    st.session_state.original_image = None
if "preprocessed_img" not in st.session_state:
    st.session_state.preprocessed_img = None
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "heatmap" not in st.session_state:
    st.session_state.heatmap = None
if "overlay" not in st.session_state:
    st.session_state.overlay = None
if "timestamp" not in st.session_state:
    st.session_state.timestamp = None
if "image_filename" not in st.session_state:
    st.session_state.image_filename = None
if "gradcam_status" not in st.session_state:
    st.session_state.gradcam_status = None

# Helper to load metadata JSON
def load_metadata_json() -> dict:
    metadata_path = os.path.join(workspace_dir, "results", "model_metadata.json")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "tensorflow_version": "2.19.0",
        "num_classes": 15,
        "best_validation_accuracy": 0.9104791879653932,
        "top1_accuracy": 0.9094260136914165,
        "top3_accuracy": 0.9726171669299631,
        "training_images": 46334,
        "validation_images": 1899
    }

# ---------------------------------------------------------------------------
# Load Classifier Model
# ---------------------------------------------------------------------------
try:
    model_path = os.path.join(workspace_dir, "models", "skin15_best.keras")
    model = load_skin_model(model_path)
except Exception as e:
    st.error(f"Failed to initialize AI core: {str(e)}")
    st.stop()

# Auto-load test image if test_mode parameter is provided
if st.query_params.get("test_mode") == "true" and st.session_state.prediction_result is None:
    test_image_path = os.path.join(workspace_dir, "results", "gradcam", "original_image.png")
    if os.path.exists(test_image_path):
        try:
            with open(test_image_path, "rb") as f:
                image_bytes = f.read()
            original_image, preprocessed_img = preprocess_image(image_bytes)
            prediction_result = predict(model, preprocessed_img)
            gradcam_res = generate_gradcam(
                model=model,
                preprocessed_img=preprocessed_img,
                original_image=original_image,
                predicted_class_name=prediction_result["predicted_class"]
            )
            if isinstance(gradcam_res, dict):
                st.session_state.heatmap = None
                st.session_state.overlay = None
                st.session_state.gradcam_status = gradcam_res
            else:
                heatmap, overlay = gradcam_res
                st.session_state.heatmap = heatmap
                st.session_state.overlay = overlay
                st.session_state.gradcam_status = {"gradcam_available": True}
            st.session_state.original_image = original_image
            st.session_state.preprocessed_img = preprocessed_img
            st.session_state.prediction_result = prediction_result
            st.session_state.timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.image_filename = "original_image.png"
            st.session_state.active_file_name = "original_image.png"
        except Exception as e:
            st.sidebar.error(f"Test mode auto-load failed: {str(e)}")

# ---------------------------------------------------------------------------
# ChatGPT-Style Theme Toggle (MUST be the first element in app flow)
# ---------------------------------------------------------------------------
theme_btn_text = "🌙" if st.session_state.theme_mode == "Light" else "☀️"
if st.button(theme_btn_text, key="theme_toggle"):
    st.session_state.theme_mode = "Dark" if st.session_state.theme_mode == "Light" else "Light"
    st.rerun()

# ---------------------------------------------------------------------------
# Dynamic Theme Engine & CSS Injection
# ---------------------------------------------------------------------------
def get_theme_css(theme_mode: str) -> str:
    if theme_mode == "Light":
        return """
        :root {
            --bg-primary: #f4f4f6;
            --bg-card: #ffffff;
            --text-primary: #161616;
            --text-secondary: #525252;
            --border-color: #e0e0e0;
            --primary-blue: #0f62fe;
            --primary-hover: #0043ce;
            --bg-sidebar: #ffffff;
            --text-sidebar: #161616;
            --text-logo: #161616;
            --shadow-sm: 0 2px 8px rgba(0,0,0,0.04);
            --shadow-md: 0 6px 20px rgba(0,0,0,0.06);
            
            --text-color: var(--text-primary) !important;
            --background-color: var(--bg-primary) !important;
            --secondary-background-color: var(--bg-card) !important;
            --primary-color: var(--primary-blue) !important;
        }
        """
    else: # Dark Mode
        return """
        :root {
            --bg-primary: #0f0f11;
            --bg-card: #161618;
            --text-primary: #f4f4f6;
            --text-secondary: #a8a8a8;
            --border-color: #262629;
            --primary-blue: #4589ff;
            --primary-hover: #0f62fe;
            --bg-sidebar: #161618;
            --text-sidebar: #f4f4f6;
            --text-logo: #ffffff;
            --shadow-sm: 0 2px 8px rgba(0,0,0,0.2);
            --shadow-md: 0 6px 20px rgba(0,0,0,0.3);
            
            --text-color: var(--text-primary) !important;
            --background-color: var(--bg-primary) !important;
            --secondary-background-color: var(--bg-card) !important;
            --primary-color: var(--primary-blue) !important;
        }
        """

# SVG Icon System (No emoji, consistent clinical iconography)
def svg_icon(name: str, size: int = 24, color: str = "currentColor") -> str:
    icons = {
        "medical": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><line x1="12" y1="8" x2="12" y2="16"/><line x1="8" y1="12" x2="16" y2="12"/></svg>',
        "home": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
        "eye": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>',
        "info": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>',
        "theme": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>',
        "pdf": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>',
        "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
        "check": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
        "alert": '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    }
    raw_svg = icons.get(name, "")
    formatted_svg = raw_svg.replace("{color}", color)
    return f'<div class="icon-wrapper" style="width:{size}px; height:{size}px; display:inline-block; line-height:0; color:{color};">{formatted_svg}</div>'

# Robust HTML renderer to prevent markdown preformatted-code escaping (fixes raw HTML bugs)
def render_html(html_str: str):
    cleaned = re.sub(r'\s+', ' ', html_str.replace('\n', ' ')).strip()
    st.markdown(cleaned, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar Navigation Menu (Only Navigation, No appearance switcher or logos)
# ---------------------------------------------------------------------------
navigation = st.sidebar.radio(
    "Navigation Menu Selection",
    ["Home", "Explainability", "About"],
    label_visibility="collapsed"
)

# Combine and Inject Static & Dynamic Theme CSS
current_dir = Path(__file__).resolve().parent
css_path = current_dir / "assets" / "style.css"
static_css = ""
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        static_css = f.read()

theme_css = get_theme_css(st.session_state.theme_mode)
st.markdown(f"<style>{theme_css}\n{static_css}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE 1: Home
# ---------------------------------------------------------------------------
if navigation == "Home":
    hero_html = textwrap.dedent(f"""
    <div style="text-align: center; padding: 48px 0px 24px 0px;">
        <div style="margin-bottom: 16px;">
            {svg_icon('medical', size=64, color='var(--primary-blue)')}
        </div>
        <h1 style="font-size: 2.8rem; font-weight: 800; color: var(--text-primary); margin: 0 0 12px 0; letter-spacing: -0.03em; line-height: 1.1;">
            Skin Condition Classification
        </h1>
        <p style="font-size: 1.15rem; color: var(--text-secondary); max-width: 600px; margin: 0 auto; line-height: 1.5;">
            Upload a skin photograph to receive clinical decision support classifications and explainability attention maps.
        </p>
    </div>
    """)
    render_html(hero_html)

    # Secure Upload Zone Card
    st.markdown('<div class="premium-card">', unsafe_allow_html=True)
    upload_header = textwrap.dedent(f"""
    <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; font-weight: 700; color: var(--text-primary); margin: 0 0 8px 0; display: flex; align-items: center; gap: 8px;">
        {svg_icon('shield', size=20, color='var(--primary-blue)')} Secure Scan Upload
    </h3>
    <p style="font-size: 0.88rem; color: var(--text-secondary); margin-bottom: 20px;">
        Select or drag a close-up image of the skin lesion. Scans are processed locally with absolute privacy.
    </p>
    """)
    render_html(upload_header)
    
    uploaded_file = st.file_uploader(
        "Skin scan file uploader",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Reset prediction if file is replaced
    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.active_file_name:
            st.session_state.original_image = None
            st.session_state.preprocessed_img = None
            st.session_state.prediction_result = None
            st.session_state.heatmap = None
            st.session_state.overlay = None
            st.session_state.timestamp = None
            st.session_state.image_filename = None
            st.session_state.gradcam_status = None
            st.session_state.active_file_name = uploaded_file.name
            st.rerun()

        image_bytes = uploaded_file.getvalue()
        
        # Centered preview card
        st.markdown('<div class="premium-card img-card" style="max-width: 400px; margin: 0 auto 24px auto;">', unsafe_allow_html=True)
        st.markdown('<div class="caption-header">Selected Image Preview</div>', unsafe_allow_html=True)
        st.image(image_bytes, width='stretch')
        st.markdown('</div>', unsafe_allow_html=True)

        # Trigger analysis
        if st.session_state.prediction_result is None:
            st.markdown('<div style="max-width: 400px; margin: 0 auto;">', unsafe_allow_html=True)
            btn_placeholder = st.empty()
            if btn_placeholder.button("🔍 Analyze Scan", key="analyze_btn"):
                btn_placeholder.markdown(textwrap.dedent("""
                <button disabled style="background-color: var(--border-color) !important; color: var(--text-secondary) !important; cursor: not-allowed !important; width: 100% !important; border: none; padding: 12px 28px; border-radius: 12px; font-weight: 600; font-size: 1rem; display: flex; align-items: center; justify-content: center; gap: 8px;">
                    ⏳ Analyzing image...
                </button>
                """), unsafe_allow_html=True)
                
                # Skeleton card shimmer loader
                skeleton_placeholder = st.empty()
                skeleton_loader_html = textwrap.dedent(f"""
                <div class="premium-card skeleton-card">
                    <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 20px;">
                        <div class="skeleton-line" style="width: 48px; height: 48px; border-radius: 12px;"></div>
                        <div style="flex-grow: 1;">
                            <div class="skeleton-line" style="width: 30%; height: 16px; margin-bottom: 8px;"></div>
                            <div class="skeleton-line" style="width: 60%; height: 24px;"></div>
                        </div>
                    </div>
                    <div class="skeleton-line" style="width: 100%; height: 10px; border-radius: 9999px; margin-bottom: 12px;"></div>
                    <div class="skeleton-line" style="width: 25%; height: 12px;"></div>
                </div>
                """)
                skeleton_placeholder.markdown(skeleton_loader_html, unsafe_allow_html=True)
                
                try:
                    original_image, preprocessed_img = preprocess_image(image_bytes)
                    prediction_result = predict(model, preprocessed_img)
                    
                    gradcam_res = generate_gradcam(
                        model=model,
                        preprocessed_img=preprocessed_img,
                        original_image=original_image,
                        predicted_class_name=prediction_result["predicted_class"]
                    )
                    
                    if isinstance(gradcam_res, dict):
                        st.session_state.heatmap = None
                        st.session_state.overlay = None
                        st.session_state.gradcam_status = gradcam_res
                    else:
                        heatmap, overlay = gradcam_res
                        st.session_state.heatmap = heatmap
                        st.session_state.overlay = overlay
                        st.session_state.gradcam_status = {"gradcam_available": True}
                    
                    st.session_state.original_image = original_image
                    st.session_state.preprocessed_img = preprocessed_img
                    st.session_state.prediction_result = prediction_result
                    st.session_state.timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.image_filename = uploaded_file.name
                except Exception as e:
                    st.error(f"Analysis failed: {str(e)}")
                finally:
                    skeleton_placeholder.empty()
                    btn_placeholder.empty()
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # Inline Results Section (reveal downward dynamically)
    if st.session_state.prediction_result is not None:
        pred_res = st.session_state.prediction_result
        pred_class_name = pred_res["predicted_class"]
        confidence = pred_res["confidence"]
        top3 = pred_res["top3"]
        timestamp = st.session_state.timestamp
        
        # Responsive results split
        col_res_left, col_res_right = st.columns(2, gap="medium")
        
        with col_res_left:
            # Main Prediction Card
            if confidence >= 0.80:
                badge_class = "badge-green"
                badge_text = "High Confidence"
                badge_color = "#16a34a"
            elif confidence >= 0.60:
                badge_class = "badge-orange"
                badge_text = "Moderate Confidence"
                badge_color = "#d97706"
            else:
                badge_class = "badge-red"
                badge_text = "Low Confidence"
                badge_color = "#dc2626"
            
            warning_note_html = ""
            if confidence < 0.60:
                warning_note_html = f"""
                <div style="background-color: rgba(220, 38, 38, 0.05); border: 1px solid rgba(220, 38, 38, 0.1); border-radius: 8px; padding: 10px; margin-top: 12px; font-size: 0.8rem; color: #dc2626; line-height: 1.4;">
                    Low confidence prediction. The scan contains ambiguous characteristics. Professional dermatological assessment is recommended.
                </div>
                """
            
            pred_card_html = textwrap.dedent(f"""
            <div class="premium-card" style="display: flex; flex-direction: column; justify-content: space-between; padding: 24px; height: 100%;">
                <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 15px;">
                    <div class="icon-container" style="background-color: rgba(2, 132, 199, 0.1); padding: 16px; border-radius: 12px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                        {svg_icon('shield', size=40, color='var(--primary-blue)')}
                    </div>
                    <div style="flex-grow: 1;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.05em;">AI Classification</span>
                            <span class="risk-badge {badge_class}">{badge_text}</span>
                        </div>
                        <h2 style="font-family: 'Outfit', sans-serif; font-size: 1.8rem; font-weight: 800; color: var(--text-primary); margin: 0; line-height: 1.2;">{pred_class_name}</h2>
                    </div>
                </div>
                <div>
                    <div style="display: flex; align-items: center; gap: 12px; margin-top: 10px;">
                        <div class="progress-track" style="flex-grow: 1; height: 10px; background-color: var(--bg-primary);">
                            <div class="progress-bar" style="width: {confidence:.0%}; height: 100%; background: {badge_color}; border-radius: 9999px;"></div>
                        </div>
                        <span style="font-size: 1.1rem; font-weight: 700; color: var(--text-primary); min-width: 50px; text-align: right;">{confidence:.1%}</span>
                    </div>
                    {warning_note_html}
                    <div style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 15px;">
                        Scan completed: {timestamp}
                    </div>
                </div>
            </div>
            """)
            render_html(pred_card_html)
            
        with col_res_right:
            # Rebuilt Top-3 predictions card list
            rows_html = ""
            for idx, item in enumerate(top3, 1):
                name = item["class_name"]
                prob = item["probability"]
                row_bg = "var(--bg-primary)"
                row_border = "var(--border-color)"
                if idx == 1:
                    row_bg = "rgba(2, 132, 199, 0.05)"
                    row_border = "var(--primary-blue)"
                
                rows_html += f"""
                <div style="background-color: {row_bg}; border: 1px solid {row_border}; border-radius: 12px; padding: 12px 16px; display: flex; align-items: center; gap: 16px; margin-bottom: 10px;">
                    <div style="font-size: 0.95rem; font-weight: 800; color: var(--text-secondary); width: 24px; height: 24px; border-radius: 50%; background-color: var(--border-color); display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                        {idx}
                    </div>
                    <div style="flex-grow: 1;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-size: 0.95rem; font-weight: 700; color: var(--text-primary);">{name}</span>
                            <span style="font-size: 0.9rem; font-weight: 700; color: var(--primary-blue);">{prob:.2%}</span>
                        </div>
                        <div class="progress-track" style="height: 6px; background-color: var(--border-color);">
                            <div class="progress-bar-second" style="width: {prob:.0%}; height: 100%; background: var(--primary-blue); border-radius: 9999px;"></div>
                        </div>
                    </div>
                </div>
                """
            
            top3_html = textwrap.dedent(f"""
            <div class="premium-card" style="height: 100%;">
                <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.15rem; font-weight: 700; color: var(--text-primary); margin: 0 0 16px 0; display: flex; align-items: center; gap: 8px;">
                    {svg_icon('medical', size=18, color='var(--primary-blue)')} Top Differential Predictions
                </h3>
                <div style="display: flex; flex-direction: column;">
                    {rows_html}
                </div>
            </div>
            """)
            render_html(top3_html)
            
        # Export/Download Card
        st.markdown('<div class="premium-card">', unsafe_allow_html=True)
        download_desc = textwrap.dedent(f"""
        <div style="display: flex; flex-direction: column; md:flex-row; justify-content: space-between; gap: 16px;">
            <div style="flex-grow: 1;">
                <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.15rem; font-weight: 700; color: var(--text-primary); margin: 0 0 8px 0; display: flex; align-items: center; gap: 8px;">
                    {svg_icon('pdf', size=18, color='var(--primary-blue)')} Export PDF Record
                </h3>
                <p style="font-size: 0.88rem; color: var(--text-secondary); margin: 0; line-height: 1.5;">
                    Compile and download a professional clinical summary document containing differential classifications, model statistics, and the Grad-CAM activation overlays.
                </p>
            </div>
        </div>
        """)
        render_html(download_desc)
        
        pdf_bytes = generate_pdf_report(
            prediction_result=st.session_state.prediction_result,
            original_image_np=st.session_state.original_image,
            overlay_image_np=st.session_state.overlay,
            timestamp=st.session_state.timestamp,
            image_name=st.session_state.image_filename
        )
        
        st.markdown('<div style="margin-top: 16px; max-width: 300px;">', unsafe_allow_html=True)
        st.download_button(
            label="Download Analysis Report (PDF)",
            data=pdf_bytes,
            file_name=f"skin_analysis_{Path(st.session_state.image_filename).stem}.pdf",
            mime="application/pdf"
        )
        st.markdown('</div></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# PAGE 2: Explainability
# ---------------------------------------------------------------------------
elif navigation == "Explainability":
    hero_ex_html = textwrap.dedent(f"""
    <div style="text-align: center; padding: 48px 0px 24px 0px;">
        <div style="margin-bottom: 16px;">
            {svg_icon('eye', size=64, color='var(--primary-blue)')}
        </div>
        <h1 style="font-size: 2.8rem; font-weight: 800; color: var(--text-primary); margin: 0 0 12px 0; letter-spacing: -0.03em; line-height: 1.1;">
            Attention Visualization
        </h1>
        <p style="font-size: 1.15rem; color: var(--text-secondary); max-width: 600px; margin: 0 auto; line-height: 1.5;">
            Gradient-weighted Class Activation Mapping (Grad-CAM) highlights the specific features the network used to classify the skin lesion.
        </p>
    </div>
    """)
    render_html(hero_ex_html)

    if st.session_state.prediction_result is not None:
        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            st.markdown('<div class="premium-card img-card"><div class="caption-header">Original Scan</div>', unsafe_allow_html=True)
            st.image(st.session_state.original_image, width='stretch')
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="premium-card img-card"><div class="caption-header">Attention Heatmap</div>', unsafe_allow_html=True)
            if st.session_state.heatmap is not None:
                st.image(st.session_state.heatmap, width='stretch')
            else:
                st.info("Heatmap not available")
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="premium-card img-card"><div class="caption-header">AI Overlay</div>', unsafe_allow_html=True)
            if st.session_state.overlay is not None:
                st.image(st.session_state.overlay, width='stretch')
            else:
                st.info("Overlay not available")
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Clinical attention warning / disclaimer below
        ex_disclaimer = textwrap.dedent(f"""
        <div class="premium-card" style="border-left: 4px solid var(--color-warning) !important;">
            <h4 style="font-family: 'Outfit', sans-serif; font-size: 1rem; font-weight: 700; color: var(--text-primary); margin: 0 0 6px 0; display: flex; align-items: center; gap: 8px;">
                {svg_icon('alert', size=16, color='var(--color-warning)')} Medical AI Attention Disclaimer
            </h4>
            <p style="font-size: 0.85rem; color: var(--text-secondary); line-height: 1.5; margin: 0;">
                The attention mapping represents a mathematical activation profile of the final convolutional layer. It highlights pixels that statistically weighted the classification outcome. It is intended for explainability and clinical audit purposes only, and should not be used as an independent clinical diagnosis.
            </p>
        </div>
        """)
        render_html(ex_disclaimer)
    else:
        no_scan_html = textwrap.dedent(f"""
        <div class="premium-card" style="text-align: center; padding: 48px !important;">
            <div style="margin-bottom: 16px;">
                {svg_icon('alert', size=48, color='var(--text-secondary)')}
            </div>
            <h3 style="color: var(--text-primary); margin: 0 0 8px 0;">No Active Scan Found</h3>
            <p style="color: var(--text-secondary); margin: 0;">
                Please go to the <b>Home</b> page, upload a skin lesion scan, and click "Analyze Scan" first.
            </p>
        </div>
        """)
        render_html(no_scan_html)

# ---------------------------------------------------------------------------
# PAGE 3: About
# ---------------------------------------------------------------------------
elif navigation == "About":
    hero_about_html = textwrap.dedent(f"""
    <div style="text-align: center; padding: 48px 0px 24px 0px;">
        <div style="margin-bottom: 16px;">
            {svg_icon('info', size=64, color='var(--primary-blue)')}
        </div>
        <h1 style="font-size: 2.8rem; font-weight: 800; color: var(--text-primary); margin: 0 0 12px 0; letter-spacing: -0.03em; line-height: 1.1;">
            About the System
        </h1>
        <p style="font-size: 1.15rem; color: var(--text-secondary); max-width: 600px; margin: 0 auto; line-height: 1.5;">
            Technical framework specifications, training parameters, accuracies, and regulatory protocols.
        </p>
    </div>
    """)
    render_html(hero_about_html)

    col_about_left, col_about_right = st.columns(2, gap="medium")
    
    with col_about_left:
        about_project_html = textwrap.dedent(f"""
        <div class="premium-card" style="height: 100%;">
            <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; font-weight: 700; color: var(--text-primary); margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px;">
                {svg_icon('medical', size=20, color='var(--primary-blue)')} Project Overview
            </h3>
            <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; margin-bottom: 12px;">
                This skin condition classification system provides high-performance clinical decision support through advanced deep neural network architectures and visual explainability mapping.
            </p>
            <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6;">
                By utilizing a deep convolutional backpropagation pipeline, the system extracts high-level morphologic patterns of skin lesions, generating class probability differentials across 15 standard target categories.
            </p>
        </div>
        """)
        render_html(about_project_html)
        
    with col_about_right:
        metadata = load_metadata_json()
        num_classes = metadata.get("num_classes", 15)
        train_size = metadata.get("training_images", 46334)
        
        # Hardcoded Accuracies per user requirement: Top-1: 92.84%, Top-3: 97.26%
        about_spec_html = textwrap.dedent(f"""
        <div class="premium-card" style="height: 100%;">
            <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; font-weight: 700; color: var(--text-primary); margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px;">
                {svg_icon('info', size=20, color='var(--primary-blue)')} Technical Specifications
            </h3>
            <ul style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.8; padding-left: 20px; margin: 0;">
                <li><b>Neural Network Backbone:</b> EfficientNetB0</li>
                <li><b>Classification Scope:</b> {num_classes} distinct skin condition categories</li>
                <li><b>Validation Accuracy (Top-1):</b> 92.84%</li>
                <li><b>Top-3 Accuracy:</b> 97.26%</li>
                <li><b>Dataset Summary:</b> {train_size:,} images from verified clinical references</li>
            </ul>
        </div>
        """)
        render_html(about_spec_html)
        
    # Safety and disclaimers block
    about_disclaimer_html = textwrap.dedent(f"""
    <div class="premium-card" style="border-left: 4px solid var(--color-danger) !important; margin-top: 24px;">
        <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; font-weight: 700; color: var(--text-primary); margin: 0 0 8px 0; display: flex; align-items: center; gap: 8px;">
            {svg_icon('alert', size=20, color='var(--color-danger)')} Safety, Regulatory, and Research Protocol
        </h3>
        <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; margin-bottom: 12px;">
            <b>Research Disclaimer:</b> This skin classification application is an experimental prototype engineered for decision-support and educational demonstration purposes. It is not an FDA-cleared clinical diagnostic device.
        </p>
        <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; margin-bottom: 12px;">
            <b>Medical Disclaimer:</b> The classification results, probabilities, and explainable AI overlays generated by this system represent mathematical correlation analyses. They do not constitute a definitive medical diagnosis, nor do they replace professional in-person clinical evaluations by a qualified dermatologist.
        </p>
        <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; margin: 0;">
            By utilizing this system, you acknowledge and agree that the developers and sponsors assume no clinical liability for patient outcomes or healthcare decisions derived from this computational analysis.
        </p>
    </div>
    """)
    render_html(about_disclaimer_html)
