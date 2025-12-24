import streamlit as st
from rag_engine import RAGEngine

st.title("🛡️ Private Knowledge Base")
if "engine" not in st.session_state:
    st.session_state.engine = RAGEngine()

uploaded_file = st.sidebar.file_uploader("Upload Company PDF", type="pdf")
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.session_state.engine.process_pdf("temp.pdf")
    st.sidebar.success("Ready to chat!")

user_input = st.chat_input("Ask about your data...")
if user_input:
    st.chat_message("user").write(user_input)
    response = st.session_state.engine.query(user_input)
    st.chat_message("assistant").write(response)