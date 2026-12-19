import html, json, os, re, tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH, METRICS_PATH = Path("voice_model.pkl"), Path("metrics.json")
SAMPLE_CLIPS = {"Demo: real call": "real.wav", "Demo: cloned call": "fake.wav"}
SAMPLE_METRICS = {"accuracy": 0.91, "precision": 0.89, "recall": 0.93, "confusion_matrix": [[45, 5], [4, 46]]}

SCAM_RULES = {
    "Urgency": (0.22, [
        "urgent", "immediately", "right now", "hurry", "last chance", "expire", "blocked", "suspended", "asap",
        "உடனே", "அவசரம்", "அவசரமாக", "இப்பவே", "இப்போதே", "தாமதிக்காமல்", "முடக்கப்படும்",
        "udane", "avasaram", "avasarama", "ippave", "ippothe", "seekiram", "block aagum", "block aidum", "time illa",
    ]),
    "Secrecy": (0.22, [
        "secret", "don't tell", "do not tell", "confidential", "keep quiet", "no one", "don't hang up", "stay on the line",
        "ரகசியம்", "யாரிடமும் சொல்லாதே", "யாரிடமும் சொல்ல வேண்டாம்", "வெளியே சொல்லாதே", "போனை கட் பண்ணாதே",
        "ragasiyam", "yaarkittayum sollatha", "yaarkittayum solla vendaam", "cut pannatha", "silent ah iru",
    ]),
    "Money request": (0.25, [
        "send money", "transfer", "wire", "cash", "ransom", "bail", "fine", "penalty", "gift card", "lakh", "rupees", "pay now", "deposit",
        "பணம்", "காசு", "அனுப்பு", "அனுப்புங்க", "கட்டணம்", "அபராதம்", "ஜாமீன்", "லட்சம்", "ரூபாய்",
        "panam", "kaasu", "anuppu", "anuppunga", "transfer pannu", "transfer pannunga", "pay pannu", "bail kattu", "laksham",
    ]),
    "OTP/UPI/bank details": (0.30, [
        "otp", "upi", "pin", "cvv", "password", "bank account", "account number", "kyc", "gpay", "phonepe", "paytm", "ifsc", "aadhaar",
        "ஓடிபி", "யுபிஐ", "பின்", "கடவுச்சொல்", "வங்கி கணக்கு", "வங்கி", "கணக்கு எண்", "கேஒய்சி", "ஆதார்", "ரகசிய எண்",
        "otp sollu", "otp sollunga", "upi pin", "pin sollu", "bank details", "kyc update", "code sollu", "card details",
    ]),
    "Relative-in-trouble": (0.26, [
        "accident", "hospital", "police", "arrested", "jail", "kidnapped", "emergency", "icu", "lawyer", "son", "daughter", "mom", "dad",
        "விபத்து", "மருத்துவமனை", "போலீஸ்", "கைது", "சிறை", "கடத்தல்", "ஆபத்து", "அம்மா", "அப்பா", "மகன்", "மகள்", "அண்ணன்", "தம்பி",
        "accident aachu", "accident aiduchu", "hospital la", "police station", "arrest pannitaanga", "jail la", "amma", "appa", "magan", "magal", "kaapathu", "aabaththu",
    ]),
}

st.set_page_config(page_title="VoiceShield", page_icon="🛡️", layout="wide")
st.markdown(
    """<style>
    .stApp{background:radial-gradient(circle at top right,#0e243d 0%,#071120 55%,#040a14 100%);color:#e2f1ff}
    section[data-testid="stSidebar"]{background:#081526;border-right:1px solid #133152}
    .hero{padding:1.1rem 1.4rem;border:1px solid #00e5ff44;border-radius:12px;background:linear-gradient(135deg,#0b1e36,#071426);margin-bottom:1rem}
    .hero h1{margin:0;color:#e8fbff;font-size:2rem}.hero p{margin:.25rem 0 0;color:#00e5ff;font-size:1rem}
    .card{background:#0c1d33;border:1px solid #173a5e;border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem}
    .ctitle{color:#8cb4d6;font-size:.82rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:.25rem}
    .cval{font-size:2rem;font-weight:700;line-height:1.15}
    .badge{display:inline-block;padding:.2rem .7rem;border-radius:999px;font-size:.8rem;font-weight:700;margin-top:.3rem}
    .tbox{background:#081424;border:1px solid #173a5e;border-radius:10px;padding:1rem;line-height:1.75;min-height:85px;color:#dceeff}
    .hit{background:#ff3d5738;border:1px solid #ff3d57;color:#ffd6dc;padding:1px 5px;border-radius:4px;font-weight:600}
    </style>""",
    unsafe_allow_html=True,
)


def _kw_pattern(kw: str) -> str:
    return rf"(?<!\w){re.escape(kw)}(?!\w)" if kw.isascii() else re.escape(kw)


HIGHLIGHT_RE = re.compile(
    "|".join(_kw_pattern(k) for k in sorted({kw for _, kws in SCAM_RULES.values() for kw in kws}, key=len, reverse=True)),
    re.IGNORECASE,
)


def _load_audio(audio_path: str):
    import librosa
    return librosa.load(audio_path, sr=16000, mono=True)


@st.cache_resource
def _load_voice_model():
    import joblib
    return joblib.load(MODEL_PATH)


def predict_voice(audio_path: str) -> float:
    """Return synthetic voice probability in [0, 1] using voice_model.pkl or demo heuristic."""
    import librosa
    y, sr = _load_audio(audio_path)
    if y.size == 0:
        return 0.0
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean, mfcc_std = mfcc.mean(axis=1), mfcc.std(axis=1)
    feat = np.concatenate([mfcc_mean, mfcc_std]).reshape(1, -1)
    if MODEL_PATH.exists():
        model = _load_voice_model()
        x = mfcc_mean.reshape(1, -1) if getattr(model, "n_features_in_", feat.shape[1]) == mfcc_mean.size else feat
        prob = model.predict_proba(x)[0][1] if hasattr(model, "predict_proba") else model.predict(x)[0]
        return float(np.clip(prob, 0.0, 1.0))
    # Placeholder heuristic (spectral flatness + MFCC variance + ZCR cues)
    flatness = float(librosa.feature.spectral_flatness(y=y).mean())
    zcr_std = float(librosa.feature.zero_crossing_rate(y).std())
    mfcc_var = float(np.mean(np.var(mfcc[1:13], axis=1)))
    return float(np.clip(0.25 + 2.2 * flatness + (0.28 if mfcc_var < 220 else 0.0) + (0.14 if zcr_std < 0.03 else 0.0), 0.05, 0.95))


@st.cache_resource
def _load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("tiny", device="cpu", compute_type="int8")


def transcribe(audio_path: str) -> str | None:
    """Transcribe audio with faster-whisper 'tiny'. Returns None on failure."""
    try:
        segments, _ = _load_whisper().transcribe(audio_path, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception:
        return None


def scam_score(text: str) -> tuple[float, list[str]]:
    """Return (score in [0, 1], matched-category reasons) for EN/Tamil/Tanglish text."""
    if not text or not text.strip():
        return 0.0, []
    total, reasons = 0.0, []
    for category, (weight, keywords) in SCAM_RULES.items():
        hits = [kw for kw in keywords if re.search(_kw_pattern(kw), text, re.IGNORECASE)]
        if hits:
            total += weight + min(0.08, 0.02 * (len(hits) - 1))
            reasons.append(f"{category}: {', '.join(dict.fromkeys(hits))}")
    return float(np.clip(total, 0.0, 1.0)), reasons


def highlight_transcript(text: str) -> str:
    parts, pos = [], 0
    for m in HIGHLIGHT_RE.finditer(text):
        parts.extend([html.escape(text[pos:m.start()]), f'<mark class="hit">{html.escape(m.group(0))}</mark>'])
        pos = m.end()
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


def resolve_sample(filename: str) -> Path | None:
    return next((p for p in (Path(f"/samples/{filename}"), Path("samples") / filename) if p.is_file()), None)


def load_metrics() -> tuple[dict, bool]:
    if METRICS_PATH.exists():
        try:
            data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if all(k in data for k in SAMPLE_METRICS):
                return data, True
        except Exception:
            pass
    return SAMPLE_METRICS, False


def risk_style(pct: float) -> tuple[str, str]:
    return ("Low", "#00e676") if pct < 35 else (("Medium", "#ffb300") if pct <= 65 else ("High", "#ff3d57"))


def make_gauge(risk_pct: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(risk_pct, 1),
        number={"suffix": "%", "font": {"color": color, "size": 52}},
        title={"text": f"<b>SCAM RISK — {label.upper()}</b>", "font": {"color": "#d6ecff", "size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#7aa2c4"},
            "bar": {"color": color, "thickness": 0.3}, "bgcolor": "#0b1a2e",
            "borderwidth": 1, "bordercolor": "#1c4066",
            "steps": [{"range": [0, 35], "color": "#00e67626"}, {"range": [35, 65], "color": "#ffb30026"}, {"range": [65, 100], "color": "#ff3d5730"}],
        },
    ))
    return fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "#d6ecff"}, height=290, margin=dict(l=25, r=25, t=55, b=15))


def make_waveform(y: np.ndarray, sr: int) -> go.Figure:
    step = max(1, len(y) // 1800)
    fig = go.Figure(go.Scatter(x=np.arange(0, len(y), step) / max(sr, 1), y=y[::step], mode="lines", line={"color": "#00e5ff", "width": 1.2}, fill="tozeroy", fillcolor="rgba(0,229,255,0.12)"))
    return fig.update_layout(
        title="Audio Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#081424", font={"color": "#cfe7ff"},
        height=230, margin=dict(l=40, r=15, t=38, b=35), xaxis={"gridcolor": "#122b47"}, yaxis={"gridcolor": "#122b47"},
    )


def make_confusion_matrix(cm: list[list[int]]) -> go.Figure:
    labels = ["Real", "Synthetic"]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, text=cm, texttemplate="<b>%{text}</b>", textfont={"size": 20, "color": "#fff"},
        colorscale=[[0, "#0b1e36"], [0.5, "#007799"], [1, "#00e5ff"]], showscale=False,
    ))
    return fig.update_layout(
        xaxis_title="Predicted Label", yaxis_title="Actual Label", yaxis={"autorange": "reversed"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#081424", font={"color": "#d6ecff"},
        height=340, margin=dict(l=40, r=20, t=20, b=40),
    )


with st.sidebar:
    st.markdown("### 🛡️ VoiceShield\n**How it works**")
    st.caption(
        "1. Extracts MFCC features to score whether a voice sounds synthetic.\n\n"
        "2. Transcribes audio locally with Whisper (`tiny`) to catch EN/Tamil/Tanglish scam cues.\n\n"
        "3. Fuses both (`50% voice + 50% scam`) into a Low / Medium / High risk verdict."
    )
    st.divider()
    st.info("🔒 **Privacy:** Audio is processed locally and never stored.")
    st.warning("⚖️ **Ethical use:** Assistive warning tool only. Use with caller consent and verify before acting.")

st.markdown('<div class="hero"><h1>🛡️ VoiceShield: Deepfake Voice-Call Scam Detector</h1><p>Catch the cloned voice before it costs you.</p></div>', unsafe_allow_html=True)
tab_detect, tab_perf = st.tabs(["🔍 Live Detection", "📊 Model Performance"])

with tab_detect:
    source = st.radio("Choose audio source", ["Upload .wav / .mp3", "Record microphone", "Sample clip"], horizontal=True)
    audio_bytes, suffix = None, ".wav"
    if source == "Upload .wav / .mp3":
        if up := st.file_uploader("Upload a call recording", type=["wav", "mp3"]):
            audio_bytes, suffix = up.getvalue(), Path(up.name).suffix or ".wav"
    elif source == "Record microphone":
        if hasattr(st, "audio_input"):
            if rec := st.audio_input("Record a short voice clip"):
                audio_bytes = rec.getvalue()
        else:
            st.warning("Microphone recording requires Streamlit >= 1.40. Please upload a file instead.")
    else:
        choice = st.selectbox("Select demo clip", list(SAMPLE_CLIPS))
        if path := resolve_sample(SAMPLE_CLIPS[choice]):
            audio_bytes, suffix = path.read_bytes(), path.suffix
        else:
            st.info(f"Sample `/samples/{SAMPLE_CLIPS[choice]}` not found. Add it to try this demo, or upload/record audio.")

    if audio_bytes:
        st.audio(audio_bytes)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            with st.spinner("Analyzing voice acoustics and transcript..."):
                y, sr = _load_audio(tmp_path)
                voice_prob = predict_voice(tmp_path)
                auto_text = transcribe(tmp_path)
        except Exception as exc:
            st.error(f"Could not analyze this audio clip: {exc}")
            y, sr, voice_prob, auto_text = None, 16000, None, None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if voice_prob is not None:
            if not MODEL_PATH.exists():
                st.caption("ℹ️ Using demo heuristic (`voice_model.pkl` not found).")
            if auto_text is None:
                st.warning("Auto-transcription unavailable (missing model, internet, or package). Paste a transcript manually below.")
                transcript = st.text_area("Manual transcript (English, Tamil, or Tanglish)", placeholder="e.g. Urgent! Transfer 50000 rupees immediately, don't tell anyone...")
            else:
                transcript = st.text_area("Transcript (edit if needed)", value=auto_text, height=95)

            scam_prob, scam_reasons = scam_score(transcript)
            risk_pct = (0.5 * voice_prob + 0.5 * scam_prob) * 100
            level, color = risk_style(risk_pct)

            c_gauge, c_cards = st.columns([1.25, 1])
            with c_gauge:
                st.plotly_chart(make_gauge(risk_pct, level, color), width="stretch")
            with c_cards:
                vc, sc = risk_style(voice_prob * 100)[1], risk_style(scam_prob * 100)[1]
                vtag = "Likely Synthetic" if voice_prob > 0.65 else ("Uncertain" if voice_prob >= 0.35 else "Likely Natural")
                st.markdown(f'<div class="card"><div class="ctitle">Voice Authenticity (Synthetic Prob.)</div><div class="cval" style="color:{vc}">{voice_prob*100:.1f}%</div><span class="badge" style="background:{vc}28;color:{vc}">{vtag}</span></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="card"><div class="ctitle">Scam Pattern Score</div><div class="cval" style="color:{sc}">{scam_prob*100:.1f}%</div><span class="badge" style="background:{sc}28;color:{sc}">{len(scam_reasons)} categor{"y" if len(scam_reasons)==1 else "ies"} matched</span></div>', unsafe_allow_html=True)

            reasons = ([f"Voice acoustics strongly resemble synthetic speech ({voice_prob*100:.0f}% synthetic)."] if voice_prob > 0.65 else ([f"Voice acoustics show moderate anomalies ({voice_prob*100:.0f}% synthetic)."] if voice_prob >= 0.35 else [])) + scam_reasons
            st.markdown("#### 🚩 Why flagged")
            if reasons:
                st.markdown(f'<div class="card"><ul style="margin:0;padding-left:1.2rem;">{"".join(f"<li>{html.escape(r)}</li>" for r in reasons)}</ul></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="card" style="border-color:#00e67666;color:#b9ffda;">No strong synthetic voice or scam-keyword indicators detected.</div>', unsafe_allow_html=True)
            if y is not None and y.size:
                st.plotly_chart(make_waveform(y, sr), width="stretch")
            st.markdown("#### 📝 Transcript (matched scam cues highlighted)")
            body = highlight_transcript(transcript) if transcript.strip() else '<span style="color:#7aa2c4;">No transcript text provided yet.</span>'
            st.markdown(f'<div class="tbox">{body}</div>', unsafe_allow_html=True)

with tab_perf:
    metrics, is_real = load_metrics()
    st.success("Loaded metrics from `metrics.json`.") if is_real else st.info("Showing **sample placeholder metrics** (`metrics.json` not found).")
    for col, label, key in zip(st.columns(3), ("Accuracy", "Precision", "Recall"), ("accuracy", "precision", "recall")):
        col.markdown(f'<div class="card"><div class="ctitle">{label}</div><div class="cval" style="color:#00e5ff">{metrics[key]*100:.1f}%</div></div>', unsafe_allow_html=True)
    st.markdown("#### Confusion Matrix")
    st.plotly_chart(make_confusion_matrix(metrics["confusion_matrix"]), width="stretch")
