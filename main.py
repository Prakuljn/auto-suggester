import streamlit as st
import asyncio
import websockets
import json
import time

st.set_page_config(page_title="Auto-Complete Tool - Multi-Model", layout="centered")
st.title("📝 Auto-Complete & Next-Word Suggestion (Transformers)")

# Model selection
model_options = ["GPT-Medium", "GPT-Neo 125M", "BLOOM-560M"]
selected_model = st.selectbox("Choose model", model_options)

if "text" not in st.session_state:
    st.session_state.text = ""
if "last_suggest_time" not in st.session_state:
    st.session_state.last_suggest_time = 0
if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

async def fetch_suggestions(text, model_name, max_words):
    uri = "ws://127.0.0.1:8000/ws/suggest"
    async with websockets.connect(uri) as ws:
        payload = json.dumps({"text": text, "model": model_name, "max_words": max_words})
        await ws.send(payload)
        data = await ws.recv()
        return json.loads(data)["suggestions"]

DEFAULT_MAX_WORDS = 5

def get_suggestions(text, model_name, max_words):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(fetch_suggestions(text, model_name, max_words))
    except Exception as e:
        return [f"Error: {e}"]


text_input = st.text_area("Type here (partial or full word for LLM suggestions)...", value=st.session_state.text, height=150, key="text")

# Debounce: only fetch suggestions if user paused typing for 0.5s
current_time = time.time()
if text_input != st.session_state.get("_last_text_input", "") or (current_time - st.session_state.last_suggest_time > 2):
    st.session_state._last_text_input = text_input
    st.session_state.last_suggest_time = current_time
    if text_input.strip():
        st.session_state.suggestions = get_suggestions(text_input, selected_model, DEFAULT_MAX_WORDS)
    else:
        st.session_state.suggestions = []

if st.session_state.suggestions:
    st.markdown("**Suggestions:**")
    for s in st.session_state.suggestions:
        st.write(f"- {s}") 
