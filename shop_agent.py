import os

import streamlit as st

MAX_QUESTIONS = 20      # ✅ NEW: per visitor session

# set_page_config must be the FIRST Streamlit command
st.set_page_config(page_title="Phone Shop Assistant", page_icon="📱", layout="wide")

# ✅ NEW: on Streamlit Cloud the key comes from "Secrets". On your PC it comes from .env
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass


from shop_core import (
    MAX_CHARS,
    POLICY_PATH,
    ask_shop,
    friendly_error,
    get_client,
    get_policy_chunks,
)

# Check the key and the policy file at start-up, with clear messages
try:
    get_client()
except Exception:
    st.error("🔑 The API key is missing. Add GEMINI_API_KEY to your .env file, then restart.")
    st.stop()

if not POLICY_PATH.exists():
    st.error("📄 The file policy.txt was not found next to shop_agent.py.")
    st.stop()

if not get_policy_chunks():
    st.error("📄 The policy.txt file is empty. Please add content to it.")
    st.stop()


def show_tools(tools):
    if tools:
        count = len([t for t in tools if t.strip().startswith("🔧")])
        with st.expander(f"🔧 Tools used ({count})"):
            for line in tools:
                st.text(line)


def handle_question(question: str, dev_mode: bool):
    with st.chat_message("user"):
        st.write(question)

    ok = False
    raw_error = ""
    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            try:
                result = ask_shop(question, st.session_state.history)   # ✏️ CHANGED: one call
                answer = result["answer"]
                tools = result["tools"]
                ok = True
            except Exception as e:
                print(f"[ERROR] {repr(e)}")
                raw_error = repr(e)
                answer = friendly_error(e)
                tools = []

        st.write(answer)
        show_tools(tools)
        if raw_error and dev_mode:
            with st.expander("🧑‍💻 Raw error (developer mode)"):
                st.code(raw_error)

    if ok:
        st.session_state.history.append({"role": "user", "text": question})
        st.session_state.history.append({"role": "assistant", "text": answer, "tools": tools})


st.title("📱 Phone Shop Assistant")
st.caption("Ask about phone prices, stock, delivery, or shop policies. "
           "The AI will answer using the shop's tools and policy document.")



if "count" not in st.session_state:
    st.session_state.count = 0
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    if st.button("🗑️ Clear chat"):
        st.session_state.history = []
        st.rerun()

    dev_mode = st.checkbox("🧑‍💻 Developer mode")

    st.markdown("""
    ---
    **Try:**
    - What is your return policy?
    - Is there a warranty on Xiaomi?
    - Total for 2 Xiaomi to Rajshahi?
    - 3 Xiaomi with coupon EID10
    """)

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.write(m["text"])
        show_tools(m.get("tools", []))

question = st.chat_input("Ask the shop assistant...", max_chars=MAX_CHARS)

if question:
    question = question.strip()

if question:
    if len(question) > MAX_CHARS:
        st.error(f"❌ Your question is too long. Please limit it to {MAX_CHARS} characters.")
    elif st.session_state.count >= MAX_QUESTIONS:                      # ✅ NEW
        st.warning("You have reached the question limit for this demo. Thank you!")
    else:
        st.session_state.count += 1                                    # ✅ NEW
        handle_question(question, dev_mode)