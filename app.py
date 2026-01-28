import streamlit as st
import pandas as pd
import ast
from zomato_core import (
    load_data, normalize_city, normalize_cuisine, extract_dictionary_from_string,
    is_valid_preferences, compare_restaurants_with_user
)
from llm_wrapper import load_client, chat_completion as llm_chat, moderation_check as llm_moderation
import json

# --- Data and OpenAI Setup ---
df, city_list, valid_cuisines = load_data()
# LLM client
client = load_client()
MODEL = "gpt-4.1-mini"

def moderation_check(user_input: str) -> bool:
    return llm_moderation(client, user_input)

def get_chat_completion(messages):
    return llm_chat(client, messages, model=MODEL, json_format=False)

# --- Streamlit Chatbot UI ---
st.set_page_config(page_title="Zomato Restaurant Chatbot", page_icon="🍽️")
st.markdown("""
    <style>
    body, .stApp {
        background: #f4f6fb !important;
    }
    .chat-outer {
        max-width: 520px;
        margin: 2.5em auto 6em auto;
        background: #fff;
        border-radius: 1.5em;
        box-shadow: 0 4px 32px #dbeafe55;
        padding: 2em 1.2em 1em 1.2em;
        min-height: 60vh;
    }
    .chat-bubble {
        border-radius: 1.2em;
        padding: 0.8em 1.2em;
        margin-bottom: 0.5em;
        max-width: 80%;
        display: inline-block;
        font-size: 1.13em;
        word-break: break-word;
        box-shadow: 0 1px 6px #e5e7eb;
    }
    .user-bubble {
        background: #2563eb;
        color: #fff;
        margin-left: 20%;
        text-align: right;
    }
    .ai-bubble {
        background: #f3f4f6;
        color: #22223b;
        margin-right: 20%;
        text-align: left;
        border: 1.5px solid #e5e7eb;
    }
    .chat-row {
        display: flex;
        align-items: flex-end;
        margin-bottom: 0.2em;
    }
    .chat-row.user { flex-direction: row-reverse; }
    .chat-row.ai { flex-direction: row; }
    .chat-input-box {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100vw;
        background: #fff;
        padding: 1em 0.5em 0.5em 0.5em;
        box-shadow: 0 -2px 16px #e5e7eb;
        z-index: 100;
        border-top: 2px solid #e5e7eb;
    }
    .stTextInput>div>div>input {
        font-size: 1.13em;
        background: #f3f4f6;
        border-radius: 1em;
        border: 1.5px solid #e5e7eb;
        color: #22223b;
    }
    .stButton>button {
        background: #2563eb;
        color: #fff;
        border-radius: 1em;
        border: none;
        font-weight: bold;
        font-size: 1.1em;
        box-shadow: 0 2px 8px #e5e7eb;
        transition: 0.2s;
    }
    .stButton>button:hover {
        background: #1e40af;
        color: #fff;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="chat-outer">', unsafe_allow_html=True)
st.title("🍽️ Zomato Restaurant Chatbot")
st.write("Chat with the assistant to get restaurant recommendations based on your preferences.")

# --- Ensure session state keys are initialized ---
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a restaurant assistant. Collect City, Cuisines, Cost, and Rating from the user. Ask follow-up questions if needed. Output only a Python dictionary when all info is collected."}
    ]
if 'history' not in st.session_state:
    st.session_state.history = []
if 'final_prefs' not in st.session_state:
    st.session_state.final_prefs = None
if 'recommendations' not in st.session_state:
    st.session_state.recommendations = None

# --- Chat display (single window, paired bubbles) ---
chat_pairs = []
history = st.session_state.history
for i in range(0, len(history), 2):
    user_msg = history[i]["content"] if i < len(history) and history[i]["role"] == "user" else None
    ai_msg = history[i+1]["content"] if i+1 < len(history) and history[i+1]["role"] == "assistant" else None
    chat_pairs.append((user_msg, ai_msg))

for user_msg, ai_msg in chat_pairs:
    if user_msg:
        st.markdown('<div class="chat-row user"><div class="chat-bubble user-bubble">👤 {}</div></div>'.format(user_msg), unsafe_allow_html=True)
    if ai_msg:
        # If the AI message is a dict string, skip displaying it as a chat bubble
        txt = ai_msg.strip()
        if txt.startswith("{") and txt.endswith("}"):
            continue
        st.markdown('<div class="chat-row ai"><div class="chat-bubble ai-bubble">🤖 {}</div></div>'.format(ai_msg), unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# --- Chat input at bottom ---
with st.container():
    st.markdown('<div class="chat-input-box">', unsafe_allow_html=True)
    user_input = st.text_input("Your message", key="user_input", label_visibility="collapsed", placeholder="Type your message and press Enter...")
    col1, col2 = st.columns([6,1])
    send = col1.button("Send", use_container_width=True)
    clear = col2.button("Clear Chat", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

if clear:
    st.session_state.messages = [st.session_state.messages[0]]
    st.session_state.history = []
    st.session_state.final_prefs = None
    st.session_state.recommendations = None
    st.experimental_rerun()

if send and user_input:
    if moderation_check(user_input):
        st.error("Your input was flagged by moderation. Please rephrase.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.history.append({"role": "user", "content": user_input})
        with st.spinner("AI is typing..."):
            reply = get_chat_completion(st.session_state.messages)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.history.append({"role": "assistant", "content": reply})
        # If reply is a dict, parse and show recommendations
        txt = reply.strip()
        if txt.startswith("{") and txt.endswith("}"):
            raw_prefs = extract_dictionary_from_string(txt)
            normalized_input = {
                'City': normalize_city(raw_prefs.get('City') or raw_prefs.get('Location'), city_list),
                'Cuisines': normalize_cuisine(raw_prefs.get('Cuisines'), valid_cuisines),
                'Rating': raw_prefs.get('Rating'),
                'Cost': int(raw_prefs.get('Average Cost') or raw_prefs.get('Cost', 0))
            }
            is_valid, missing_key = is_valid_preferences(normalized_input)
            if not is_valid:
                st.warning(f"Please clarify your preferred {missing_key.lower()}.")
            else:
                st.session_state.final_prefs = normalized_input
                top_restaurants = compare_restaurants_with_user(normalized_input, df)
                if not top_restaurants:
                    st.info("No restaurants matched your preferences.")
                else:
                    st.session_state.recommendations = top_restaurants

if st.session_state.final_prefs and st.session_state.recommendations:
    st.markdown("---")
    st.success("✅ Final structured preferences captured:")
    st.json(st.session_state.final_prefs)
    st.markdown("### 🍽️ Top Restaurant Recommendations:")
    for i, r in enumerate(st.session_state.recommendations, 1):
        st.markdown(f"**{i}. {r['Restaurant Name']}** — {r['Cuisines']} | {r['City']} | Cost: ₹{r['Average Cost']} | Rating: {r['Rating']}")
