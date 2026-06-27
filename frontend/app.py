import streamlit as st
import requests
import base64
import time
from io import BytesIO
from PIL import Image
import os

st.set_page_config(page_title="VisualDebate", page_icon="none", layout="wide", initial_sidebar_state="collapsed")
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8080")

def local_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif !important;
        background-color: #050816 !important;
        color: #F8FAFC !important;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Layout */
    .stApp {
        background-color: #050816 !important;
    }
    
    /* Premium Cards */
    .premium-card {
        background-color: #0B1020;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 24px -4px rgba(0, 0, 0, 0.5);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .premium-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px -4px rgba(0, 0, 0, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    
    /* Hero Section */
    .hero-title {
        font-size: 64px;
        font-weight: 700;
        background: linear-gradient(90deg, #6C63FF, #4F46E5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 18px;
        color: #94A3B8;
        font-weight: 400;
        margin-bottom: 40px;
    }
    
    /* Metrics */
    .metric-value {
        font-size: 32px;
        font-weight: 600;
        color: #F8FAFC;
    }
    .metric-label {
        font-size: 13px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    
    /* Badges */
    .pill-badge {
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        display: inline-block;
        margin-right: 8px;
        margin-bottom: 12px;
    }
    .badge-checkworthy { background: rgba(108, 99, 255, 0.1); color: #6C63FF; border: 1px solid rgba(108, 99, 255, 0.2); }
    .badge-supported { background: rgba(34, 197, 94, 0.1); color: #22C55E; border: 1px solid rgba(34, 197, 94, 0.2); }
    .badge-ambiguous { background: rgba(245, 158, 11, 0.1); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.2); }
    .badge-contradicted { background: rgba(239, 68, 68, 0.1); color: #EF4444; border: 1px solid rgba(239, 68, 68, 0.2); }
    .badge-noevidence { background: rgba(148, 163, 184, 0.08); color: #64748B; border: 1px solid rgba(148, 163, 184, 0.15); }
    .badge-fallacy { background: rgba(239, 68, 68, 0.1); color: #EF4444; border: 1px solid rgba(239, 68, 68, 0.2); }
    
    /* Claims Section */
    .claim-item {
        background: #12182B;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-left: 3px solid #6C63FF;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .claim-text {
        font-size: 16px;
        line-height: 1.6;
        color: #E2E8F0;
        margin-bottom: 16px;
    }
    .evidence-block {
        background: #0B1020;
        border-radius: 6px;
        padding: 16px;
        border-left: 2px solid #4F46E5;
        margin-top: 12px;
        font-size: 14px;
        color: #CBD5E1;
    }
    .evidence-source {
        font-size: 12px;
        color: #94A3B8;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .evidence-source a { color: #6C63FF; text-decoration: none; }
    .evidence-source a:hover { text-decoration: underline; }
    .rebuttal-block {
        background: rgba(108, 99, 255, 0.05);
        border: 1px solid rgba(108, 99, 255, 0.1);
        border-radius: 6px;
        padding: 16px;
        margin-top: 12px;
        font-size: 14px;
        color: #E2E8F0;
    }
    
    /* Circular Score Progress Ring */
    .circular-chart { display: block; margin: 0 auto; max-width: 80%; max-height: 250px; }
    .circle-bg { fill: none; stroke: rgba(255, 255, 255, 0.05); stroke-width: 3.8; }
    .circle { fill: none; stroke-width: 2.8; stroke-linecap: round; animation: progress 1s ease-out forwards; }
    @keyframes progress { 0% { stroke-dasharray: 0 100; } }
    .percentage { fill: #F8FAFC; font-family: 'Inter', sans-serif; font-size: 0.5em; text-anchor: middle; font-weight: 700; }
    .score-label { fill: #94A3B8; font-family: 'Inter', sans-serif; font-size: 0.15em; text-anchor: middle; }
    
    /* Fix Streamlit Input Colors */
    .stTextInput > div > div > input {
        background-color: #0B1020 !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #6C63FF, #4F46E5) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        transition: opacity 0.2s ease !important;
        width: 100% !important;
    }
    .stButton > button:hover { opacity: 0.9 !important; }
    
    /* Breakdown Items */
    .breakdown-row {
        display: flex;
        justify-content: space-between;
        padding: 12px 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 14px;
    }
    .breakdown-row:last-child { border-bottom: none; }
    .breakdown-label { color: #94A3B8; }
    .breakdown-val { color: #F8FAFC; font-weight: 600; }
    
    /* Loading Spinner Styling */
    .loading-step { margin-bottom: 12px; color: #94A3B8; font-size: 14px; display: flex; align-items: center; }
    .loading-icon { margin-right: 12px; }
    .loading-active { color: #6C63FF; font-weight: 600; }
    </style>
    """, unsafe_allow_html=True)

local_css()

# Render Hero
st.markdown("""
<div style='text-align: center; margin-top: 40px; margin-bottom: 40px;'>
    <div class='hero-title'>VisualDebate</div>
    <div class='hero-subtitle'>AI-Powered Credibility Intelligence Platform</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<h3 style='color: #F8FAFC;'>Settings</h3>", unsafe_allow_html=True)
tone = st.sidebar.selectbox("Rebuttal Tone", ["Formal", "Aggressive", "Sarcastic", "Academic"])

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    input_method = st.radio("Input Source", ["YouTube URL", "File Upload"], horizontal=True, label_visibility="collapsed")
    youtube_url, uploaded_file = None, None
    if input_method == "YouTube URL":
        youtube_url = st.text_input("Enter video link...", placeholder="https://youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader("Upload media", type=["mp4", "mp3", "wav"])
    
    analyze_btn = st.button("Run Full Analysis")

if analyze_btn:
    if not youtube_url and not uploaded_file:
        st.warning("Please provide an input.")
        st.stop()

    # Premium Loading Visualizer
    progress_placeholder = st.empty()
    with progress_placeholder.container():
        st.markdown("""
        <div class='premium-card' style='max-width: 400px; margin: 0 auto;'>
            <div style='margin-bottom: 20px; font-weight: 600; font-size: 16px; color: #F8FAFC;'>Orchestrating AI Pipeline</div>
            <div class='loading-step loading-active'><span class='loading-icon'>⏳</span> Extracting Media</div>
            <div class='loading-step'><span class='loading-icon'>⏳</span> Transcribing & Semantic Segmentation</div>
            <div class='loading-step'><span class='loading-icon'>⏳</span> Identifying Claims & Fallacies</div>
            <div class='loading-step'><span class='loading-icon'>⏳</span> Live Fact Retrieval</div>
            <div class='loading-step'><span class='loading-icon'>⏳</span> Calculating Credibility Matrix</div>
        </div>
        """, unsafe_allow_html=True)

    try:
        start_time = time.time()
        if input_method == "YouTube URL":
            resp = requests.post(f"{GATEWAY_URL}/analyze", json={"youtube_url": youtube_url, "tone": tone}, timeout=600)
        else:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            data = {"tone": tone}
            resp = requests.post(f"{GATEWAY_URL}/analyze/upload", files=files, data=data, timeout=600)

        progress_placeholder.empty()

        if resp.status_code == 200:
            result = resp.json()
            analysis_status = result.get("analysis_status", "success")
            
            if analysis_status == "TRANSCRIPT_LANGUAGE_MISMATCH":
                st.error("Transcript language mismatch. Pipeline aborted securely.")
                st.stop()
                
            if result.get("status") == "insufficient_signal":
                st.markdown("""
                <div class='premium-card' style='border-left: 4px solid #F59E0B;'>
                    <h3 style='margin:0 0 10px 0; color:#F59E0B;'>Insufficient Signal</h3>
                    <p style='margin:0; color:#94A3B8;'>No factual claims or fallacies were detected in this transcript.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                title = result.get('title', 'Video Analysis')
                st.markdown(f"<h2 style='color:#F8FAFC; margin-bottom: 24px; font-size: 24px; font-weight: 600;'>{title}</h2>", unsafe_allow_html=True)
            
            # Transparency Metrics Row
            confidences = result.get("confidences", {})
            metrics_html = f"""
<div style='display: flex; gap: 20px; margin-bottom: 32px; flex-wrap: wrap;'>
<div class='premium-card' style='flex: 1; min-width: 150px; text-align: center; margin-bottom: 0; padding: 20px;'>
<div class='metric-value'>{int(confidences.get('transcription', 0)*100)}%</div>
<div class='metric-label'>Transcription</div>
</div>
<div class='premium-card' style='flex: 1; min-width: 150px; text-align: center; margin-bottom: 0; padding: 20px;'>
<div class='metric-value'>{int(confidences.get('language', 0)*100)}%</div>
<div class='metric-label'>Language ID</div>
</div>
<div class='premium-card' style='flex: 1; min-width: 150px; text-align: center; margin-bottom: 0; padding: 20px;'>
<div class='metric-value'>{int(confidences.get('claim_classifier', 0)*100)}%</div>
<div class='metric-label'>Claim Engine</div>
</div>
<div class='premium-card' style='flex: 1; min-width: 150px; text-align: center; margin-bottom: 0; padding: 20px;'>
<div class='metric-value'>{int(confidences.get('evidence', 0)*100)}%</div>
<div class='metric-label'>Fact Retrieval</div>
</div>
<div class='premium-card' style='flex: 1; min-width: 150px; text-align: center; margin-bottom: 0; padding: 20px; border-bottom: 3px solid #6C63FF;'>
<div class='metric-value'>{int(confidences.get('overall', 0)*100)}%</div>
<div class='metric-label'>Overall Sync</div>
</div>
</div>
"""
            st.markdown(metrics_html, unsafe_allow_html=True)
            
            if result.get("status") == "success":
                scol1, scol2, scol3 = st.columns([1, 1.5, 1.5])
                score = result.get("overall_score", 100)
                
                # SVG Ring calculation
                ring_color = "#22C55E" if score >= 80 else "#F59E0B" if score >= 50 else "#EF4444"
                dash_array = f"{score}, 100"
                
                with scol1:
                    st.markdown(f"""
<div class='premium-card' style='text-align: center; height: 100%; display: flex; flex-direction: column; justify-content: center;'>
    <svg viewBox="0 0 36 36" class="circular-chart" style="margin-bottom: 10px;">
        <path class="circle-bg" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
        <path class="circle" stroke-dasharray="{dash_array}" stroke="{ring_color}" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
        <text x="18" y="20.35" class="percentage">{score:.0f}</text>
        <text x="18" y="26" class="score-label">CREDIBILITY</text>
    </svg>
</div>
""", unsafe_allow_html=True)
                
                with scol2:
                    breakdown = result.get("breakdown", {})
                    st.markdown(f"""
<div class='premium-card' style='height: 100%;'>
    <h4 style='color: #F8FAFC; font-size: 16px; margin: 0 0 20px 0; font-weight: 600;'>Score Breakdown</h4>
    <div class='breakdown-row'>
        <span class='breakdown-label'>Claim Quality</span>
        <span class='breakdown-val'>{breakdown.get('claim_quality', 100):.1f}</span>
    </div>
    <div class='breakdown-row'>
        <span class='breakdown-label'>Evidence Support</span>
        <span class='breakdown-val'>{breakdown.get('evidence_support', 100):.1f}</span>
    </div>
    <div class='breakdown-row'>
        <span class='breakdown-label'>Logical Consistency</span>
        <span class='breakdown-val'>{breakdown.get('logical_consistency', 100):.1f}</span>
    </div>
</div>
""", unsafe_allow_html=True)
                    
                with scol3:
                    chart_b64 = result.get("chart_base64")
                    if chart_b64:
                        st.markdown("<div class='premium-card' style='height: 100%; padding: 12px;'><h4 style='color: #F8FAFC; font-size: 16px; margin: 0 0 10px 10px; font-weight: 600;'>Timeline</h4>", unsafe_allow_html=True)
                        st.image(Image.open(BytesIO(base64.b64decode(chart_b64))), use_container_width=True)
                        st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<h3 style='color: #F8FAFC; margin-top: 40px; margin-bottom: 24px; font-size: 20px; font-weight: 600;'>Semantic Analysis Log</h3>", unsafe_allow_html=True)
            
            for seg in result.get("timeline", []):
                is_checkworthy = seg.get("checkworthy", False)
                verdict = seg.get("fact_check_verdict", "no_evidence_found")
                fallacy = seg.get("fallacy")
                rebuttal = seg.get("rebuttal")
                
                badges_html = ""
                if is_checkworthy:
                    badges_html += "<span class='pill-badge badge-checkworthy'>CHECKWORTHY</span>"
                    if verdict == "supported": badges_html += "<span class='pill-badge badge-supported'>SUPPORTED</span>"
                    elif verdict == "contradicted": badges_html += "<span class='pill-badge badge-contradicted'>CONTRADICTED</span>"
                    elif verdict == "ambiguous_evidence": badges_html += "<span class='pill-badge badge-ambiguous'>AMBIGUOUS</span>"
                    elif verdict == "no_evidence_found": badges_html += "<span class='pill-badge badge-noevidence'>NO EVIDENCE FOUND</span>"
                
                if fallacy and fallacy != "No Fallacy":
                    badges_html += f"<span class='pill-badge badge-fallacy'>FALLACY: {fallacy.upper()}</span>"
                
                evidence_html = ""
                fc_meta = seg.get("fact_check_metadata")
                reasoning = seg.get("fact_check_reasoning", "")
                
                if is_checkworthy and verdict == "no_evidence_found":
                    evidence_html = f"""
<div class='evidence-block' style='border-left-color: #64748B;'>
<div class='evidence-source' style='color: #64748B;'>Could not verify — no indexed sources available</div>
<div style='font-size: 13px; color: #94A3B8; margin-top: 8px;'>{reasoning}</div>
</div>
"""
                elif is_checkworthy and verdict == "ambiguous_evidence":
                    source_label = fc_meta.get('source', 'Unknown') if fc_meta else 'Unknown'
                    source_url = fc_meta.get('url', '#') if fc_meta else '#'
                    source_title = fc_meta.get('title', '') if fc_meta else ''
                    evidence_html = f"""
<div class='evidence-block' style='border-left-color: #F59E0B;'>
<div class='evidence-source'><span style='color:#F59E0B;'>⚠ AMBIGUOUS</span> — <a href='{source_url}' target='_blank'>{source_label} - {source_title}</a></div>
<div style='font-style: italic;'>"{seg.get('fact_check_result', '')}"</div>
<div style='font-size: 13px; color: #94A3B8; margin-top: 8px;'>{reasoning}</div>
</div>
"""
                elif is_checkworthy and fc_meta and fc_meta.get("source") != "None":
                    evidence_html = f"""
<div class='evidence-block'>
<div class='evidence-source'>Source: <a href='{fc_meta.get('url', '#')}' target='_blank'>{fc_meta.get('source')} - {fc_meta.get('title')}</a></div>
<div style='font-style: italic;'>"{seg.get('fact_check_result', '')}"</div>
<div style='font-size: 13px; color: #94A3B8; margin-top: 8px;'>{reasoning}</div>
</div>
"""

                rebuttal_html = ""
                if rebuttal:
                    rebuttal_html = f"<div class='rebuttal-block'><b>AI Context:</b> {rebuttal}</div>"

                st.markdown(f"""
<div class='claim-item'>
<div style='font-size: 12px; color: #94A3B8; margin-bottom: 8px;'>{seg['start']}s - {seg.get('end', 0)}s</div>
{badges_html}
<div class='claim-text'>{seg['text']}</div>
{evidence_html}
{rebuttal_html}
</div>
""", unsafe_allow_html=True)
                
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to backend: {e}")
