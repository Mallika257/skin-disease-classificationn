import os
import sys
import datetime
import json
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
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Skin Condition Classification System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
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
            pass

# ---------------------------------------------------------------------------
# Theme Toggle button
# ---------------------------------------------------------------------------
theme_btn_text = "🌙" if st.session_state.theme_mode == "Light" else "☀️"
if st.button(theme_btn_text, key="theme_toggle"):
    st.session_state.theme_mode = "Dark" if st.session_state.theme_mode == "Light" else "Light"
    st.rerun()

# ---------------------------------------------------------------------------
# CSS and Dynamic Colors Theme Injection
# ---------------------------------------------------------------------------
def get_theme_css(theme_mode: str) -> str:
    if theme_mode == "Light":
        return """
            :root {
                --bg-primary: #F8FAFC;
                --bg-card: #FFFFFF;
                --bg-nav: rgba(255, 255, 255, 0.85);
                --text-primary: #0F172A;
                --text-secondary: #475569;
                --border-color: #E2E8F0;
                --shadow-sm: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px -1px rgba(0, 0, 0, 0.05);
                --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
                --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -4px rgba(0, 0, 0, 0.05);
                --shimmer-gradient: linear-gradient(90deg, #E2E8F0 25%, #F1F5F9 50%, #E2E8F0 75%);
                --primary-blue: #2563EB;
                --primary-hover: #1D4ED8;
                --accent-teal: #14B8A6;
                --color-success: #16A34A;
                --color-warning: #F59E0B;
                --color-danger: #DC2626;
                --hero-svg-opacity: 0.95;
                --hero-anim-bg: transparent;
                --hero-anim-primary: #2563EB;
                --hero-anim-secondary: #60A5FA;
                --hero-anim-accent: #2563EB;
                --hero-anim-glow: #93C5FD;
            }
        """
    else:
        return """
            :root {
                --bg-primary: #0F172A;
                --bg-card: #1E293B;
                --bg-nav: rgba(15, 23, 42, 0.85);
                --text-primary: #F8FAFC;
                --text-secondary: #94A3B8;
                --border-color: #334155;
                --shadow-sm: 0 1px 3px 0 rgba(0, 0, 0, 0.3), 0 1px 2px -1px rgba(0, 0, 0, 0.3);
                --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -2px rgba(0, 0, 0, 0.3);
                --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -4px rgba(0, 0, 0, 0.3);
                --shimmer-gradient: linear-gradient(90deg, #334155 25%, #475569 50%, #334155 75%);
                --primary-blue: #3B82F6;
                --primary-hover: #2563EB;
                --accent-teal: #14B8A6;
                --color-success: #16A34A;
                --color-warning: #F59E0B;
                --color-danger: #DC2626;
                --hero-svg-opacity: 0.65;
                --hero-anim-bg: #071426;
                --hero-anim-primary: #00C8FF;
                --hero-anim-secondary: #4F9DFF;
                --hero-anim-accent: #7DD3FC;
                --hero-anim-glow: #00C8FF;
            }
        """

css_path = Path(__file__).resolve().parent / "assets" / "style.css"
static_css = ""
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        static_css = f.read()

st.html(f"<style>{get_theme_css(st.session_state.theme_mode)}\n{static_css}</style>")

# ---------------------------------------------------------------------------
# Navigation Bar (Fixed Top)
# ---------------------------------------------------------------------------
nav_html = """
<nav class="sticky-nav">
  <a href="#home" class="nav-brand">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
      <line x1="12" y1="8" x2="12" y2="16"/>
      <line x1="8" y1="12" x2="16" y2="12"/>
    </svg>
    <span>AI Skin Condition Classification System</span>
  </a>
  <div class="nav-links">
    <a href="#home">Home</a>
    <a href="#analyze">Analyze</a>
    <a href="#explainability">Explainability</a>
    <a href="#about">About</a>
  </div>
</nav>
"""
st.html(nav_html)

# ---------------------------------------------------------------------------
# Section 1: Home
# ---------------------------------------------------------------------------
st.html('<div id="home" class="section-anchor"></div>')

with st.container(border=True):
    hero_svg_content = """<svg viewBox="0 0 500 500" fill="none" xmlns="http://www.w3.org/2000/svg" style="width: 100%; height: auto; max-width: 500px; display: block; margin: auto; overflow: visible;">
  <defs>
    <!-- Grid Pattern -->
    <pattern id="medical-grid" width="30" height="30" patternUnits="userSpaceOnUse">
      <path d="M 30 0 L 0 0 0 30" fill="none" stroke="var(--hero-anim-primary)" stroke-width="0.5" opacity="0.08" />
    </pattern>

    <!-- Radial Gradient for Glow -->
    <radialGradient id="radial-glow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="var(--hero-anim-glow)" stop-opacity="0.25" />
      <stop offset="50%" stop-color="var(--hero-anim-secondary)" stop-opacity="0.05" />
      <stop offset="100%" stop-color="var(--hero-anim-glow)" stop-opacity="0" />
    </radialGradient>

    <!-- Scanning Laser Gradient -->
    <linearGradient id="scan-beam-grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="var(--hero-anim-primary)" stop-opacity="0" />
      <stop offset="30%" stop-color="var(--hero-anim-primary)" stop-opacity="0.2" />
      <stop offset="50%" stop-color="var(--hero-anim-accent)" stop-opacity="0.45" />
      <stop offset="70%" stop-color="var(--hero-anim-primary)" stop-opacity="0.2" />
      <stop offset="100%" stop-color="var(--hero-anim-primary)" stop-opacity="0" />
    </linearGradient>
  </defs>

  <style>
    /* Concentric Scanner Rings Rotations */
    @keyframes rotate-cw {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }
    @keyframes rotate-ccw {
      from { transform: rotate(360deg); }
      to { transform: rotate(0deg); }
    }
    .ring-clockwise {
      animation: rotate-cw 40s linear infinite;
      transform-origin: 250px 250px;
    }
    .ring-counter {
      animation: rotate-ccw 40s linear infinite;
      transform-origin: 250px 250px;
    }

    /* Vertical scanner sweep (repeats every 6 seconds) */
    @keyframes scan-sweep-anim {
      0% { transform: translateY(70px); opacity: 0; }
      15% { opacity: 0.15; }
      85% { opacity: 0.15; }
      100% { transform: translateY(430px); opacity: 0; }
    }
    .scan-beam-line {
      animation: scan-sweep-anim 6s linear infinite;
    }

    /* Breathing radial glow */
    @keyframes breath-glow {
      0%, 100% { transform: scale(0.98); opacity: 0.4; }
      50% { transform: scale(1.02); opacity: 0.6; }
    }
    .breathing-glow {
      animation: breath-glow 8s ease-in-out infinite;
      transform-origin: 250px 250px;
    }

    /* Floating Face Wireframe */
    @keyframes face-breathe {
      0%, 100% { transform: translateY(0px) scale(1); }
      50% { transform: translateY(-6px) scale(1.005); }
    }
    .face-wireframe {
      animation: face-breathe 8s ease-in-out infinite;
      transform-origin: 250px 250px;
    }

    /* DNA Waves Floating animation */
    @keyframes dna-float {
      0%, 100% { transform: translateY(0px); }
      50% { transform: translateY(-5px); }
    }
    .dna-floating-group {
      animation: dna-float 10s ease-in-out infinite;
      transform-origin: 250px 220px;
    }

    /* Floating particles animations */
    @keyframes float-p1 { 0%, 100% { transform: translate(0, 0); opacity: 0.2; } 50% { transform: translate(4px, -6px); opacity: 0.7; } }
    @keyframes float-p2 { 0%, 100% { transform: translate(0, 0); opacity: 0.3; } 50% { transform: translate(-5px, -3px); opacity: 0.8; } }
    @keyframes float-p3 { 0%, 100% { transform: translate(0, 0); opacity: 0.1; } 50% { transform: translate(3px, 5px); opacity: 0.6; } }
    @keyframes float-p4 { 0%, 100% { transform: translate(0, 0); opacity: 0.4; } 50% { transform: translate(-3px, 4px); opacity: 0.9; } }
    @keyframes float-p5 { 0%, 100% { transform: translate(0, 0); opacity: 0.2; } 50% { transform: translate(5px, 2px); opacity: 0.7; } }
    @keyframes float-p6 { 0%, 100% { transform: translate(0, 0); opacity: 0.3; } 50% { transform: translate(-4px, -5px); opacity: 0.8; } }
    @keyframes float-p7 { 0%, 100% { transform: translate(0, 0); opacity: 0.15; } 50% { transform: translate(2px, -4px); opacity: 0.6; } }
    @keyframes float-p8 { 0%, 100% { transform: translate(0, 0); opacity: 0.35; } 50% { transform: translate(-3px, 3px); opacity: 0.85; } }
    @keyframes float-p9 { 0%, 100% { transform: translate(0, 0); opacity: 0.25; } 50% { transform: translate(4px, 4px); opacity: 0.75; } }
    @keyframes float-p10 { 0%, 100% { transform: translate(0, 0); opacity: 0.18; } 50% { transform: translate(-2px, -6px); opacity: 0.68; } }

    .p1 { animation: float-p1 7s ease-in-out infinite; }
    .p2 { animation: float-p2 9s ease-in-out infinite; }
    .p3 { animation: float-p3 8s ease-in-out infinite; }
    .p4 { animation: float-p4 10s ease-in-out infinite; }
    .p5 { animation: float-p5 6s ease-in-out infinite; }
    .p6 { animation: float-p6 11s ease-in-out infinite; }
    .p7 { animation: float-p7 7.5s ease-in-out infinite; }
    .p8 { animation: float-p8 8.5s ease-in-out infinite; }
    .p9 { animation: float-p9 9.5s ease-in-out infinite; }
    .p10 { animation: float-p10 6.5s ease-in-out infinite; }
  </style>

  <!-- Ambient Radial Glow background (breathing) -->
  <circle cx="250" cy="250" r="230" fill="url(#radial-glow)" class="breathing-glow" />

  <!-- Subtle Medical Grid (3% opacity) -->
  <rect width="100%" height="100%" fill="url(#medical-grid)" opacity="0.375" />

  <!-- DNA curves behind the head -->
  <g class="dna-floating-group" opacity="0.08">
    <path d="M 30,220 C 100,120 150,320 250,220 C 350,120 400,320 470,220" stroke="var(--hero-anim-secondary)" stroke-width="1.2" fill="none" stroke-dasharray="2 2" />
    <path d="M 30,220 C 100,320 150,120 250,220 C 350,320 400,120 470,220" stroke="var(--hero-anim-accent)" stroke-width="1.2" fill="none" />
    
    <line x1="85" y1="170" x2="85" y2="270" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
    <line x1="140" y1="210" x2="140" y2="230" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
    <line x1="195" y1="265" x2="195" y2="175" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
    <line x1="305" y1="175" x2="305" y2="265" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
    <line x1="360" y1="210" x2="360" y2="230" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
    <line x1="415" y1="270" x2="415" y2="170" stroke="var(--hero-anim-primary)" stroke-width="0.75" />
  </g>

  <!-- 10 Floating micro-particles -->
  <g class="particles-group">
    <circle cx="90" cy="150" r="1.5" fill="var(--hero-anim-accent)" class="p1" />
    <circle cx="160" cy="110" r="1.2" fill="var(--hero-anim-primary)" class="p2" />
    <circle cx="210" cy="130" r="2.0" fill="var(--hero-anim-accent)" class="p3" />
    <circle cx="280" cy="90" r="1.5" fill="var(--hero-anim-secondary)" class="p4" />
    <circle cx="340" cy="120" r="1.2" fill="var(--hero-anim-accent)" class="p5" />
    <circle cx="410" cy="160" r="2.5" fill="var(--hero-anim-primary)" class="p6" />
    <circle cx="110" cy="350" r="1.5" fill="var(--hero-anim-accent)" class="p7" />
    <circle cx="380" cy="330" r="1.2" fill="var(--hero-anim-secondary)" class="p8" />
    <circle cx="130" cy="270" r="2.0" fill="var(--hero-anim-primary)" class="p9" />
    <circle cx="360" cy="250" r="1.5" fill="var(--hero-anim-accent)" class="p10" />
  </g>

  <!-- Two Concentric slowly rotating HUD rings -->
  <g class="ring-clockwise">
    <ellipse cx="250" cy="250" rx="190" ry="65" stroke="var(--hero-anim-primary)" stroke-width="0.75" stroke-dasharray="12 8 4 8" fill="none" opacity="0.15" />
  </g>
  <g class="ring-counter">
    <ellipse cx="250" cy="250" rx="175" ry="58" stroke="var(--hero-anim-secondary)" stroke-width="0.5" stroke-dasharray="6 6" fill="none" opacity="0.12" />
  </g>

  <!-- Main Hologram Head + 12 Glowing Nodes & Connections -->
  <g class="face-wireframe">
    <!-- 3D Face Wireframe Mesh -->
    <g class="mesh-lines" stroke="var(--hero-anim-primary)" stroke-width="0.8" opacity="0.3">
      <!-- Horizontal Contours -->
      <path d="M 200,135 C 230,125 270,125 300,135" fill="none" />
      <path d="M 175,175 C 220,155 280,155 325,175" fill="none" />
      <path d="M 160,215 C 210,190 290,190 338,215" stroke-width="1.0" fill="none" />
      <path d="M 152,255 C 205,230 295,230 338,255" stroke-width="1.0" fill="none" />
      <path d="M 155,295 C 200,270 290,270 328,295" fill="none" />
      <path d="M 165,335 C 205,315 280,315 310,335" fill="none" />
      <path d="M 195,375 C 220,365 265,365 285,375" fill="none" />

      <!-- Vertical Contours -->
      <path d="M 250,110 C 200,110 180,140 170,180 C 165,200 160,210 150,225 C 140,240 135,248 155,252 C 145,260 140,268 155,272 C 145,280 145,288 155,292 C 148,310 140,325 165,338 C 190,350 220,370 230,410"
            stroke-width="1.8" fill="none" stroke-linecap="round" opacity="0.75" />
      <path d="M 250,110 C 310,110 340,150 340,210 C 340,270 330,330 290,380 C 270,400 250,405 230,410"
            stroke="var(--hero-anim-secondary)" stroke-width="1.2" fill="none" opacity="0.45" />

      <path d="M 250,110 C 230,120 205,150 195,190 C 190,210 185,225 175,240 C 165,255 165,260 178,264 C 170,274 170,280 178,284 C 172,298 168,315 185,328 C 205,340 230,360 240,410"
            fill="none" opacity="0.3" />
      <path d="M 250,110 C 270,120 295,150 295,190 C 295,230 285,260 278,280 C 270,300 265,320 270,340 C 275,360 260,385 250,410"
            fill="none" opacity="0.35" />
      <path d="M 250,110 C 290,120 318,150 318,200 C 318,250 308,290 298,320 C 288,350 270,375 250,410"
            fill="none" opacity="0.3" />
    </g>

    <!-- 12 Neural Network Node Connections -->
    <g class="mesh-connections" stroke="var(--hero-anim-secondary)" stroke-width="0.75" opacity="0.35">
      <!-- N1 to N2 --> <line x1="250" y1="110" x2="170" y2="180" />
      <!-- N1 to N10 --> <line x1="250" y1="110" x2="320" y2="180" />
      <!-- N2 to N3 --> <line x1="170" y1="180" x2="150" y2="240" />
      <!-- N2 to N11 --> <line x1="170" y1="180" x2="210" y2="190" />
      <!-- N3 to N4 --> <line x1="150" y1="240" x2="160" y2="300" />
      <!-- N3 to N11 --> <line x1="150" y1="240" x2="210" y2="190" />
      <!-- N4 to N5 --> <line x1="160" y1="300" x2="180" y2="360" />
      <!-- N4 to N12 --> <line x1="160" y1="300" x2="280" y2="260" />
      <!-- N5 to N6 --> <line x1="180" y1="360" x2="240" y2="400" />
      <!-- N6 to N7 --> <line x1="240" y1="400" x2="300" y2="390" />
      <!-- N7 to N8 --> <line x1="300" y1="390" x2="340" y2="320" />
      <!-- N8 to N9 --> <line x1="340" y1="320" x2="330" y2="250" />
      <!-- N8 to N12 --> <line x1="340" y1="320" x2="280" y2="260" />
      <!-- N9 to N10 --> <line x1="330" y1="250" x2="320" y2="180" />
      <!-- N9 to N12 --> <line x1="330" y1="250" x2="280" y2="260" />
      <!-- N10 to N11 --> <line x1="320" y1="180" x2="210" y2="190" />
      <!-- N11 to N12 --> <line x1="210" y1="190" x2="280" y2="260" />
    </g>

    <!-- 12 Glowing Neural Nodes -->
    <g class="mesh-nodes" fill="var(--hero-anim-accent)" opacity="0.9">
      <circle cx="250" cy="110" r="3.5" />
      <circle cx="170" cy="180" r="3.5" />
      <circle cx="150" cy="240" r="4.0" />
      <circle cx="160" cy="300" r="3.5" />
      <circle cx="180" cy="360" r="4.0" />
      <circle cx="240" cy="400" r="4.5" />
      <circle cx="300" cy="390" r="4.5" />
      <circle cx="340" cy="320" r="3.5" />
      <circle cx="330" cy="250" r="4.0" />
      <circle cx="320" cy="180" r="3.5" />
      <circle cx="210" cy="190" r="3.0" />
      <circle cx="280" cy="260" r="3.0" />
    </g>
  </g>

  <!-- Vertical sweep scanner beam -->
  <g class="scan-beam-line">
    <line x1="60" y1="0" x2="440" y2="0" stroke="url(#scan-beam-grad)" stroke-width="2.5" />
  </g>

  <!-- Floating Medical Cross Symbols -->
  <g stroke="var(--hero-anim-secondary)" stroke-width="1.5" opacity="0.3" stroke-linecap="round">
    <path d="M 110 140 H 118 M 114 136 V 144">
      <animateTransform attributeName="transform" type="translate" values="0,0; 2,-8; 0,0" dur="10s" repeatCount="indefinite" />
    </path>
    <path d="M 380 340 H 388 M 384 336 V 344">
      <animateTransform attributeName="transform" type="translate" values="0,0; -4,-6; 0,0" dur="12s" repeatCount="indefinite" />
    </path>
  </g>
</svg>"""

    st.html(f"""
    <div class="premium-hero-section">
      <!-- Background Glows -->
      <div class="hero-bg-glows">
        <div class="glow-blue"></div>
        <div class="glow-teal"></div>
      </div>
      <div class="hero-bg-network"></div>

      <div class="premium-hero-left">
        <h1 class="hero-title">AI Skin Condition Classification System</h1>
        <p class="hero-subtitle">A professional, deep learning-assisted classification utility providing clinical decision-support and visual attention localization.</p>
        <div class="hero-buttons">
          <a href="#analyze" class="btn-primary">Analyze Skin Image</a>
          <a href="#about" class="btn-secondary">Learn More</a>
        </div>
        <div class="hero-privacy-notice">
          <span>🔒 Processing is executed locally. No patient data or skin images are stored on external servers.</span>
        </div>
      </div>

      <div class="premium-hero-right">
        <div class="illustration-wrapper">
          {hero_svg_content}
        </div>
      </div>
    </div>
    """)

# ---------------------------------------------------------------------------
# Section 2: Clinical Scan Analysis
# ---------------------------------------------------------------------------
st.html('<div id="analyze" class="section-anchor"></div>')

st.markdown("## Clinical Scan Analysis")
st.markdown("Select or drag a close-up image of the skin lesion for model inference.")

with st.container(border=True):
    uploaded_file = st.file_uploader(
        "Skin scan file uploader",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

if uploaded_file is not None:
    # Reset prediction if file is replaced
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

    # Image Preview Layout inside professional container
    col_preview_left, col_preview_mid, col_preview_right = st.columns([1, 2, 1])
    with col_preview_mid:
        with st.container(border=True):
            st.markdown("**Selected Image Preview**")
            st.image(uploaded_file.getvalue(), width='stretch')

    # Analyze Trigger Button
    if st.session_state.prediction_result is None:
        col_btn_l, col_btn_c, col_btn_r = st.columns([1, 2, 1])
        with col_btn_c:
            analyze_btn_clicked = st.button("🔍 Analyze Lesion Scan", key="analyze_btn")

        if analyze_btn_clicked:
            with st.spinner("Analyzing skin image..."):
                try:
                    image_bytes = uploaded_file.getvalue()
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
                st.rerun()

    # Inference Results Card (Visible once analyzed)
    if st.session_state.prediction_result is not None:
        pred_res = st.session_state.prediction_result
        pred_class_name = pred_res["predicted_class"]
        confidence = pred_res["confidence"]
        top3 = pred_res["top3"]
        timestamp = st.session_state.timestamp

        if confidence >= 0.80:
            badge_text = "🟢 High Confidence"
        elif confidence >= 0.60:
            badge_text = "🟡 Moderate Confidence"
        else:
            badge_text = "🔴 Low Confidence"

        col_res_left, col_res_right = st.columns(2, gap="large")

        with col_res_left:
            with st.container(border=True):
                st.markdown("### Primary AI Classification")
                st.metric(label="Predicted Condition", value=pred_class_name, delta=badge_text, delta_color="off")
                st.progress(confidence, text=f"Classification Probability: {confidence:.1%}")
                st.caption(f"Completed: {timestamp}  |  Model: EfficientNetB0")

        with col_res_right:
            with st.container(border=True):
                st.markdown("### Differential Diagnostic Probabilities")
                for idx, item in enumerate(top3, 1):
                    name = item["class_name"]
                    prob = item["probability"]

                    col_rank, col_disease, col_prog_bar, col_pct = st.columns([1, 4, 6, 2])
                    with col_rank:
                        st.markdown(f"**#{idx}**")
                    with col_disease:
                        st.write(name)
                    with col_prog_bar:
                        st.progress(prob)
                    with col_pct:
                        st.write(f"**{prob:.2%}**")

        # PDF Report Compilation Card
        with st.container(border=True):
            st.markdown("### Generate Clinical Summary")
            st.write(
                "Compile and export a comprehensive diagnostic record containing primary and differential "
                "classifications, metadata statistics, and attention mapping overlays."
            )

            pdf_bytes = generate_pdf_report(
                prediction_result=st.session_state.prediction_result,
                original_image_np=st.session_state.original_image,
                overlay_image_np=st.session_state.overlay,
                timestamp=st.session_state.timestamp,
                image_name=st.session_state.image_filename
            )

            st.download_button(
                label="📄 Download Analysis PDF Report",
                data=pdf_bytes,
                file_name=f"clinical_scan_report_{Path(st.session_state.image_filename).stem}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

# ---------------------------------------------------------------------------
# Section 3: Explainability & Attention Mapping
# ---------------------------------------------------------------------------
st.html('<div id="explainability" class="section-anchor"></div>')

st.markdown("## Explainability & Attention Mapping")
st.markdown("Visualizing neural activations through Gradient-weighted Class Activation Mapping (Grad-CAM).")

if st.session_state.prediction_result is not None:
    col_ex1, col_ex2, col_ex3 = st.columns(3, gap="large")

    with col_ex1:
        with st.container(border=True):
            st.markdown("**Original Image**")
            st.image(st.session_state.original_image, width='stretch')

    with col_ex2:
        with st.container(border=True):
            st.markdown("**Attention Heatmap**")
            if st.session_state.heatmap is not None:
                st.image(st.session_state.heatmap, width='stretch')
            else:
                st.info("Heatmap not available")

    with col_ex3:
        with st.container(border=True):
            st.markdown("**AI Overlay**")
            if st.session_state.overlay is not None:
                st.image(st.session_state.overlay, width='stretch')
            else:
                st.info("Overlay not available")

    st.warning(
        "⚠️ **Explainable AI Diagnostic Audit Disclaimer:** Attention heatmaps generated by the Grad-CAM "
        "backpropagation protocol denote regions of high spatial relevance weighting during classification. "
        "These localization profiles are statistical correlations derived from final convolutional layer parameters "
        "and are designed for medical engineering audits. They do not constitute histological or physiological boundaries."
    )
else:
    with st.container(border=True):
        st.info("ℹ️ Please upload and analyze a skin scan in the **Analyze** section first.")

# ---------------------------------------------------------------------------
# Section 4: About
# ---------------------------------------------------------------------------
st.html('<div id="about" class="section-anchor"></div>')

st.markdown("## About the System")

# 1. Project Overview
with st.container(border=True):
    st.markdown("### Project Overview")
    st.write(
        "This system runs an EfficientNetB0 convolutional neural network architecture trained to classify skin "
        "photographs across fifteen distinct clinical dermatological categories. The goal of this application is "
        "to assist clinicians by providing classification support and visual attention maps that indicate the "
        "features the network focused on during classification."
    )

# 2. EfficientNetB0, 15 Skin Conditions, Explainable AI (Grad-CAM)
with st.container(border=True):
    st.markdown("### Technical Framework & Methodology")
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown("**EfficientNetB0**")
        st.write("A state-of-the-art convolutional neural network optimized for accuracy and efficiency.")
    with col2:
        st.markdown("**15 Skin Conditions**")
        st.write("The network is trained to classify skin lesion scans into 15 standard clinical categories.")
    with col3:
        st.markdown("**Explainable AI (Grad-CAM)**")
        st.write("Generates activation maps highlighting pixels that statistically weighted the classification outcome.")

# 3. Medical Disclaimer
st.error(
    "⚠️ **Regulatory & Clinical Research Disclaimer:** This application is a technical demonstration developed "
    "exclusively for academic research and decision-support modeling. It does not carry FDA clearance or CE mark "
    "approval and must not be used as a primary diagnostic mechanism. Classification parameters and predicted "
    "probabilities do not constitute diagnostic medical evaluations. All results must be verified by a certified "
    "healthcare professional."
)

# 4. Authors, Institution, Mentor
with st.container(border=True):
    st.markdown("### Project Attributions")
    col_auth, col_inst, col_ment = st.columns(3, gap="medium")
    with col_auth:
        st.markdown("**Authors**")
        st.write("1.Ganesh Lokare")
        st.write("2.M Namrata")
        st.write("3.U Mallika")
    with col_inst:
        st.markdown("**Institution**")
        st.write("Ballari Institute of Techonology and Management, Ballari")
    with col_ment:
        st.markdown("**Mentor**")
        st.write("Dr.Bharathi Ainapure")
