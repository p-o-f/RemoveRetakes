import streamlit as st
import os
import torch
from faster_whisper import WhisperModel
from pydub import AudioSegment
from difflib import SequenceMatcher

# To run it:
# python -m streamlit run exterminator.py


# 1. Similarity Logic (Handles stutters and retakes)
def get_similarity(a, b):
    a_txt, b_txt = a.lower().strip(), b.lower().strip()
    if not a_txt or not b_txt: return 0.0
    
    # Check 1: Sequence Ratio (Standard similarity)
    ratio = SequenceMatcher(None, a_txt, b_txt).ratio()
    
    # Check 2: Prefix Match (Handles "This consis-" vs "This consists of...")
    # If the fumble is the start of the next take, it's a retake.
    is_prefix = b_txt.startswith(a_txt[:len(a_txt)//2]) if len(a_txt) > 3 else False
    
    return max(ratio, 1.0 if is_prefix else 0.0)

# 2. Transcription Engine (Uses your 4080)
def process_audio(input_path):
    # Using 'large-v3' for maximum accuracy with stutters
    # Using 'float16' for 4080 speed boost
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    st.info("🚀 4080 is transcribing... (Large-v3 Model)")
    segments, _ = model.transcribe(input_path, beam_size=5, word_timestamps=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip(), "keep": True} for s in segments]

# 3. Streamlit GUI
st.set_page_config(page_title="Agentic Trimmer", layout="wide")
st.title("✂️ Local Retake Exterminator")

uploaded_file = st.file_uploader("Upload Commentary MP3", type=["mp3", "wav"])

if uploaded_file:
    temp_path = "raw_input.mp3"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if 'data' not in st.session_state:
        # Step A: Transcribe
        raw_data = process_audio(temp_path)
        
        # Step B: Agentic Logic (Last Take Wins)
        # If segment i is similar to segment i+1, mark i as False
        for i in range(len(raw_data) - 1):
            if get_similarity(raw_data[i]['text'], raw_data[i+1]['text']) > 0.55:
                raw_data[i]['keep'] = False
        
        st.session_state.data = raw_data

    # UI: Review and Approval
    st.subheader("Final Script Review")
    st.caption("AI-flagged retakes are struck through. Uncheck 'Keep' to manually remove others.")
    
    for i, seg in enumerate(st.session_state.data):
        c1, c2, c3 = st.columns([1, 6, 1])
        with c1: st.text(f"{seg['start']:.1f}s")
        with c2:
            txt = f"~~{seg['text']}~~" if not seg['keep'] else seg['text']
            st.markdown(txt)
        with c3:
            st.session_state.data[i]['keep'] = st.checkbox("Keep", value=seg['keep'], key=f"s_{i}")

    if st.button("🏁 Export Clean MP3", type="primary"):
        with st.spinner("Stitching..."):
            audio = AudioSegment.from_file(temp_path)
            out = AudioSegment.empty()
            
            for seg in st.session_state.data:
                if seg['keep']:
                    # Add 150ms padding to make it sound natural
                    s_ms = max(0, int(seg['start'] * 1000) - 100)
                    e_ms = int(seg['end'] * 1000) + 150
                    out += audio[s_ms:e_ms]
            
            out.export("final_edit.mp3", format="mp3")
            with open("final_edit.mp3", "rb") as f:
                st.download_button("Download Result", f, file_name="cleaned_commentary.mp3")
            st.success("Export Complete!")