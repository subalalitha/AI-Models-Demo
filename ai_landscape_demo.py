"""
AI in Action: Vision, Language & Speech
------------------------------------------
Three quick industry demos, one per AI modality from the "AI Landscape" slide:

  1. Computer Vision -> AI Quality Inspector (upload a photo, get a pass/fail read)
  2. NLP             -> Maintenance Note -> Structured Ticket
  3. Speech AI        -> Voice Note -> Action Items (record from the mic, live)

All three use pretrained foundation models via API (Claude for vision, Groq's
Whisper for speech-to-text, Gemini/Groq for language) -- nothing is trained
in this app. Participants see no API keys; the presenter sets them once
under App settings -> Secrets:

    CLAUDE_API_KEY = "sk-ant-..."
    GEMINI_API_KEY = "..."
    GROQ_API_KEY = "..."
"""

import base64
import io
import json
import time

import requests
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="AI in Action: Vision, Language & Speech", layout="wide")

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    .verdict-pill{
        display:inline-block; font-weight:700; font-size:0.9rem;
        padding:5px 16px; border-radius:999px; color:#fff; margin-right:10px;
    }
    .pass{background:#0C9C8D;} .review{background:#D98A2B;} .fail{background:#D9506B;}
    .field-label{font-weight:700; font-size:0.8rem; text-transform:uppercase; letter-spacing:.03em; color:#5B6472; margin-top:10px;}
    .reasoning-box{
        background:#FAFBFC; border-left:3px solid #171B21; padding:10px 14px;
        border-radius:6px; font-size:0.9rem; margin-top:8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI in Action: Vision, Language & Speech")
st.caption("Three quick demos — one per AI capability — each solving a real shop-floor or back-office task.")


def get_secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

CLAUDE_KEY = get_secret("CLAUDE_API_KEY")
GEMINI_KEY = get_secret("GEMINI_API_KEY")
GROQ_KEY = get_secret("GROQ_API_KEY")


def parse_json_block(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    return json.loads(cleaned.strip())


class TransientError(Exception):
    pass


def call_with_retry(fn, max_retries=2):
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except TransientError as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
    raise last_err


def raise_for_status(resp, provider):
    if not resp.ok:
        try:
            msg = resp.json().get("error", {}).get("message", f"HTTP {resp.status_code}")
        except Exception:
            msg = f"HTTP {resp.status_code}"
        if resp.status_code in (429, 500, 502, 503, 529):
            raise TransientError(msg)
        raise RuntimeError(f"{provider} ({resp.status_code}): {msg}")


tab_vision, tab_nlp, tab_speech = st.tabs(["🖼️ Computer Vision", "📝 NLP", "🎙️ Speech AI"])

# =====================================================================
# TAB 1 — COMPUTER VISION: AI Quality Inspector
# =====================================================================
with tab_vision:
    st.subheader("AI Quality Inspector")
    st.caption(
        "Upload a photo of any part, product, or packaging — the model looks for visible "
        "damage, defects, or quality issues, the same way a QC pretrained vision model would."
    )

    def make_sample_image() -> bytes:
        img = Image.new("RGB", (500, 320), (150, 155, 160))
        d = ImageDraw.Draw(img)
        d.rectangle([30, 30, 470, 290], outline=(60, 60, 65), width=6)
        for i in range(40, 470, 40):
            d.line([(i, 30), (i, 290)], fill=(130, 135, 140), width=2)
        d.line([(120, 90), (260, 160), (210, 230), (340, 260)], fill=(180, 30, 30), width=4)
        d.ellipse([330, 80, 370, 120], outline=(180, 30, 30), width=4)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if "vision_bytes" not in st.session_state:
        st.session_state.vision_bytes = None

    c1, c2 = st.columns([1, 1])
    with c1:
        uploaded = st.file_uploader("Upload a photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded:
            st.session_state.vision_bytes = uploaded.read()
        if st.button("Or use an illustrative sample image"):
            st.session_state.vision_bytes = make_sample_image()

    if st.session_state.vision_bytes:
        c1.image(st.session_state.vision_bytes, caption="Image to inspect", width=320)

        if c1.button("Inspect this image", disabled=not CLAUDE_KEY):
            with st.status("Running vision model…", expanded=False):
                try:
                    b64 = base64.b64encode(st.session_state.vision_bytes).decode()
                    prompt = (
                        "You are a QC vision inspector. Look at this image and check for visible "
                        "damage, defects, wear, contamination, or quality issues on the item shown. "
                        "If it's a diagram/illustration rather than a real product photo, note that too. "
                        "Respond with ONLY valid JSON, no markdown fences, in exactly this format: "
                        '{"verdict": "PASS" | "NEEDS REVIEW" | "FAIL", "confidence": <0-100>, '
                        '"observations": ["obs 1", "obs 2"], "recommendation": "one sentence next step"}'
                    )
                    resp = requests.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={
                            "x-api-key": CLAUDE_KEY,
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json",
                        },
                        json={
                            "model": "claude-sonnet-4-6",
                            "max_tokens": 500,
                            "messages": [{
                                "role": "user",
                                "content": [
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                                    {"type": "text", "text": prompt},
                                ],
                            }],
                        },
                        timeout=30,
                    )
                    raise_for_status(resp, "Claude")
                    data = resp.json()
                    text_block = next((b["text"] for b in data.get("content", []) if b.get("type") == "text"), None)
                    st.session_state.vision_result = parse_json_block(text_block)
                except Exception as e:
                    st.session_state.vision_result = None
                    c2.error(f"Couldn't inspect the image ({e}).")

    if not CLAUDE_KEY:
        c1.warning("Vision isn't configured yet — the presenter needs to add CLAUDE_API_KEY under App settings → Secrets.")

    if st.session_state.get("vision_result"):
        r = st.session_state.vision_result
        v = r.get("verdict", "?")
        css = "pass" if v == "PASS" else ("fail" if v == "FAIL" else "review")
        c2.markdown(f'<span class="verdict-pill {css}">{v}</span>'
                     f'<span style="color:#5B6472;font-size:0.85rem;">{r.get("confidence","?")}% confidence</span>',
                     unsafe_allow_html=True)
        c2.markdown('<div class="field-label">Observations</div>', unsafe_allow_html=True)
        for o in r.get("observations", []):
            c2.markdown(f"- {o}")
        c2.markdown(f'<div class="reasoning-box">👉 {r.get("recommendation","")}</div>', unsafe_allow_html=True)

# =====================================================================
# TAB 2 — NLP: Maintenance Note -> Structured Ticket
# =====================================================================
with tab_nlp:
    st.subheader("Maintenance Note → Structured Ticket")
    st.caption("Paste a free-text note from a technician, operator, or customer — the model extracts a structured, routable ticket.")

    SAMPLE_NOTE_1 = ("Compressor unit 3 in Line B started making a loud grinding noise around 2 PM shift start. "
                      "Oil pressure gauge reading was fluctuating between 20-45 psi instead of steady 40 psi. "
                      "Operator stopped the machine as precaution. This is the second time this month - similar "
                      "issue happened on the 3rd. Need someone to check bearing assembly before next shift starts tonight.")
    SAMPLE_NOTE_2 = ("Weaving machine 7 producing fabric with recurring thread breaks every 15-20 minutes on the "
                      "left selvage. Quality checked - breakage seems related to tension setting, not raw material "
                      "batch. Machine was serviced 2 weeks ago. Production has fallen behind by approx 200 meters "
                      "today due to repeated stoppages.")

    if "note_text" not in st.session_state:
        st.session_state.note_text = SAMPLE_NOTE_1

    n1, n2, n3 = st.columns(3)
    if n1.button("Load Sample: Compressor Issue"):
        st.session_state.note_text = SAMPLE_NOTE_1
    if n2.button("Load Sample: Weaving Line Issue"):
        st.session_state.note_text = SAMPLE_NOTE_2
    if n3.button("Clear", key="clear_note"):
        st.session_state.note_text = ""

    note = st.text_area("Paste the note here:", value=st.session_state.note_text, height=140, key="note_input")

    if not GEMINI_KEY:
        st.warning("NLP isn't configured yet — the presenter needs to add GEMINI_API_KEY under App settings → Secrets.")

    if st.button("Extract Ticket", disabled=not GEMINI_KEY):
        if len(note.strip()) < 15:
            st.error("Paste a note first (at least a sentence or two).")
        else:
            with st.status("Running language model…", expanded=False):
                try:
                    prompt = f"""Extract a structured maintenance/quality ticket from this free-text note:
\"\"\"{note}\"\"\"

Respond with ONLY valid JSON, no markdown fences, in exactly this format:
{{"category": "Mechanical" | "Electrical" | "Quality" | "Safety" | "Other", "urgency": "Low" | "Medium" | "High" | "Critical", "equipment": "equipment/line mentioned", "summary": "one sentence summary", "recommendedAction": "one sentence next step"}}"""
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
                    resp = requests.post(
                        url,
                        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_KEY},
                        json={"contents": [{"parts": [{"text": prompt}]}]},
                        timeout=30,
                    )
                    raise_for_status(resp, "Gemini")
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    st.session_state.ticket_result = parse_json_block(text)
                except Exception as e:
                    st.session_state.ticket_result = None
                    st.error(f"Couldn't extract a ticket ({e}).")

    if st.session_state.get("ticket_result"):
        r = st.session_state.ticket_result
        urgency_color = {"Low": "#0C9C8D", "Medium": "#D98A2B", "High": "#D9506B", "Critical": "#B42318"}.get(r.get("urgency"), "#5B6472")
        colA, colB = st.columns(2)
        colA.markdown(f'<div class="field-label">Category</div>{r.get("category","-")}', unsafe_allow_html=True)
        colB.markdown(f'<div class="field-label">Urgency</div><span style="color:{urgency_color};font-weight:700;">{r.get("urgency","-")}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="field-label">Equipment</div>{r.get("equipment","-")}', unsafe_allow_html=True)
        st.markdown(f'<div class="field-label">Summary</div>{r.get("summary","-")}', unsafe_allow_html=True)
        st.markdown(f'<div class="reasoning-box">👉 {r.get("recommendedAction","")}</div>', unsafe_allow_html=True)

# =====================================================================
# TAB 3 — SPEECH AI: Voice Note -> Action Items
# =====================================================================
with tab_speech:
    st.subheader("Voice Note → Action Items")
    st.caption("Record a short voice note (shift handover, customer call, meeting note) — the model transcribes it and pulls out action items.")

    if not GROQ_KEY:
        st.warning("Speech AI isn't configured yet — the presenter needs to add GROQ_API_KEY under App settings → Secrets.")

    audio = st.audio_input("Record a voice note (10-30 seconds is plenty)")

    if audio and st.button("Transcribe & Summarize", disabled=not GROQ_KEY):
        with st.status("Transcribing with Whisper…", expanded=False):
            try:
                def transcribe():
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {GROQ_KEY}"},
                        files={"file": ("note.wav", audio.getvalue(), "audio/wav")},
                        data={"model": "whisper-large-v3-turbo"},
                        timeout=60,
                    )
                    raise_for_status(resp, "Groq Whisper")
                    return resp.json().get("text", "")
                transcript = call_with_retry(transcribe)
                st.session_state.transcript = transcript

                def summarize():
                    prompt = f"""Here is a transcript of a workplace voice note:
\"\"\"{transcript}\"\"\"

Respond with ONLY valid JSON, no markdown fences, in exactly this format:
{{"summary": "one sentence summary", "actionItems": ["action 1", "action 2"], "urgency": "Low" | "Medium" | "High"}}"""
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {GROQ_KEY}"},
                        json={"model": "qwen/qwen3-32b", "messages": [{"role": "user", "content": prompt}]},
                        timeout=30,
                    )
                    raise_for_status(resp, "Groq")
                    text = resp.json()["choices"][0]["message"]["content"]
                    return parse_json_block(text)
                st.session_state.speech_result = call_with_retry(summarize)
            except Exception as e:
                st.session_state.speech_result = None
                st.error(f"Couldn't process the recording ({e}).")

    if st.session_state.get("transcript"):
        st.markdown('<div class="field-label">Transcript</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="reasoning-box">🗣️ {st.session_state.transcript}</div>', unsafe_allow_html=True)

    if st.session_state.get("speech_result"):
        r = st.session_state.speech_result
        urgency_color = {"Low": "#0C9C8D", "Medium": "#D98A2B", "High": "#D9506B"}.get(r.get("urgency"), "#5B6472")
        st.markdown(f'<div class="field-label">Urgency</div><span style="color:{urgency_color};font-weight:700;">{r.get("urgency","-")}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="field-label">Summary</div>{r.get("summary","-")}', unsafe_allow_html=True)
        st.markdown('<div class="field-label">Action Items</div>', unsafe_allow_html=True)
        for a in r.get("actionItems", []):
            st.markdown(f"- {a}")
