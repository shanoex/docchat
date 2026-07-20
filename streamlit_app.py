import streamlit as st
import requests

API_URL = "http://localhost:8000"  # change this once deployed

st.set_page_config(page_title="DocChat", page_icon="📄")
st.title("📄 DocChat — Multi-Agent RAG")

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "history" not in st.session_state:
    st.session_state.history = []

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None and st.session_state.session_id is None:
    with st.spinner("Indexing document..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        resp = requests.post(f"{API_URL}/upload", files=files)
        if resp.status_code == 200:
            st.session_state.session_id = resp.json()["session_id"]
            st.success(f"Indexed {uploaded_file.name}")
        else:
            st.error(f"Upload failed: {resp.text}")

if st.session_state.session_id:
    question = st.chat_input("Ask something about the document...")
    for role, msg in st.session_state.history:
        with st.chat_message(role):
            st.write(msg)

    if question:
        st.session_state.history.append(("user", question))
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = requests.post(
                    f"{API_URL}/chat",
                    json={"session_id": st.session_state.session_id, "question": question},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.write(data["answer"])
                    if data.get("sources"):
                        with st.expander("Sources"):
                            for s in data["sources"]:
                                st.write(f"- {s.get('source')}, page {s.get('page')}")
                    st.session_state.history.append(("assistant", data["answer"]))
                else:
                    st.error(f"Error: {resp.text}")
else:
    st.info("Upload a PDF to start chatting.")
