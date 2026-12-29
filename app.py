"""KnowledgeShield AI — simple Streamlit frontend for main.py."""
import os
from urllib.parse import urlsplit

import requests
import streamlit as st

st.set_page_config(page_title="KnowledgeShield AI", page_icon="🛡️", layout="wide")

# Change with API_BASE_URL if your backend runs on another port.
API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
url = urlsplit(API)
if not (url.hostname and not url.username and not url.password
        and not url.query and not url.fragment
        and (url.scheme == "https" or
             (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}))):
    st.error("Use a localhost API URL or an HTTPS backend URL.")
    st.stop()

for key, value in {"token": None, "user": {}, "chat": [], "last": {}}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def api_call(method, path, **kwargs):
    headers = {}
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    return requests.request(method, API + path, headers=headers,
                            timeout=120, allow_redirects=False, **kwargs)


def logout():
    st.session_state.token = None
    st.session_state.user = {}
    st.session_state.chat = []
    st.session_state.last = {}


st.title("🛡️ KnowledgeShield AI")
st.caption("Secure document intelligence · Hybrid & intelligent RAG")

if not st.session_state.token:
    st.subheader("Sign in")
    with st.form("login", clear_on_submit=True):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if not username.strip() or not password:
            st.warning("Enter your username and password.")
        else:
            try:
                response = api_call("POST", "/login",
                                    data={"username": username.strip(), "password": password})
                if response.status_code == 200:
                    st.session_state.token = response.json()["access_token"]
                    me = api_call("GET", "/me")
                    if me.status_code == 200:
                        st.session_state.user = me.json()
                        st.rerun()
                    else:
                        logout()
                        st.error("Could not verify your account.")
                elif response.status_code == 429:
                    st.warning("Too many login attempts. Please wait.")
                else:
                    st.error("Login failed. Check your credentials or backend.")
            except (requests.RequestException, ValueError, KeyError):
                logout()
                st.error("Unable to connect to the backend.")
    st.stop()

# Verify the current identity with the server, not a client-selected role.
try:
    me = api_call("GET", "/me")
    if me.status_code == 401:
        logout()
        st.rerun()
    if me.status_code != 200:
        st.error("Account verification is unavailable. Please retry.")
        if st.button("Sign out"):
            logout()
            st.rerun()
        st.stop()
    if me.json() != st.session_state.user:
        logout()
        st.rerun()
except (requests.RequestException, ValueError):
    st.error("Backend is unavailable.")
    if st.button("Sign out"):
        logout()
        st.rerun()
    st.stop()

with st.sidebar:
    st.header("Workspace")
    st.text(st.session_state.user.get("username", ""))
    st.caption("Role: " + str(st.session_state.user.get("role", "")))
    st.divider()
    if st.button("Clear chat"):
        st.session_state.chat = []
        st.session_state.last = {}
        st.rerun()
    if st.button("Logout"):
        logout()
        st.rerun()

last = st.session_state.last
trace = last.get("retrieval", {})
latency = last.get("total_latency_ms")
a, b, c, d = st.columns(4)
a.metric("Retrieval", str(trace.get("strategy", "—")).title())
b.metric("Response time", f"{latency / 1000:.2f} s" if isinstance(latency, (int, float)) else "—")
c.metric("Sources", len(last.get("sources", [])) if last else "—")
d.metric("Fallback", ("Used" if trace.get("fallback_used") else "Not used") if trace else "—")

st.divider()
for message in st.session_state.chat:
    with st.chat_message(message["role"]):
        st.text(message["text"])
        for source in message.get("sources", []):
            page = f" · Page {source['page']}" if source.get("page") else ""
            st.text(f"[{source['id']}] {source['source']}{page}")

question = st.chat_input("Ask your company documents…", max_chars=2000)
if question and question.strip():
    st.session_state.chat.append({"role": "user", "text": question})
    with st.spinner("Searching authorized documents…"):
        try:
            response = api_call("POST", "/ask", json={"question": question})
            if response.status_code == 401:
                logout()
                st.rerun()
            if response.status_code == 200:
                data = response.json()
                st.session_state.last = data
                answer = data.get("answer", "No answer returned.")
                sources = data.get("sources", [])
            elif response.status_code == 403:
                answer, sources = "Request blocked by the security policy.", []
            elif response.status_code == 429:
                answer, sources = "Rate limit reached. Please try again later.", []
            else:
                answer, sources = "The backend could not process the question.", []
        except (requests.RequestException, ValueError):
            answer, sources = "Backend unavailable or request timed out.", []

    st.session_state.chat.append({"role": "assistant", "text": answer, "sources": sources})
    st.session_state.chat = st.session_state.chat[-40:]
    st.rerun()
