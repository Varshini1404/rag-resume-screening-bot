import streamlit as st
from utils import load_pdfs, split_documents, create_vectorstore

from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

st.set_page_config(page_title="Resume RAG Bot", layout="wide")
st.title("📄 AI Resume Screening Bot")

uploaded_files = st.file_uploader(
    "Upload Resume PDFs",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} resumes uploaded!")

    with st.spinner("Processing resumes..."):
        docs = load_pdfs(uploaded_files)
        chunks = split_documents(docs)
        vectorstore = create_vectorstore(chunks)

        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        # Local LLM (FREE)
        llm = Ollama(model="tinyllama")

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

    st.success("Ready! Ask your query 👇")

    query = st.text_input("Search candidates")

    if query:
        with st.spinner("Searching best candidates..."):
            result = qa_chain.invoke({"query": query})

            st.subheader("🧠 Answer")
            st.write(result["result"])

            st.subheader("📄 Matching Resume Sections")
            for doc in result["source_documents"]:
                st.write(doc.page_content[:500])
                st.divider()