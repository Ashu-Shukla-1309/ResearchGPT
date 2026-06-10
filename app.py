import time
import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 1. SETUP & API KEY ---
st.set_page_config(page_title="ResearchGPT", page_icon="📄")
st.title("📄 ResearchGPT: Academic RAG Assistant")

api_key = st.sidebar.text_input("Enter Google API Key", type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

    # --- 2. UPLOAD & PROCESS PDF ---
    uploaded_file = st.file_uploader("Upload a Research Paper (PDF)", type="pdf")
    
    if uploaded_file:
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getvalue())
            
        with st.spinner("Processing document & building vector space..."):
            # Load and Split
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
            splits = text_splitter.split_documents(docs)
            
            # --- 3. VECTOR DATABASE (ChromaDB) ---
            # --- 3. VECTOR DATABASE (ChromaDB with API Rate Limit Handling) ---
            embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
            
            # Initialize an empty Chroma database
            vectorstore = Chroma(embedding_function=embeddings)
            
            # Process chunks in small batches to respect Free Tier API quotas
            batch_size = 5
            total_batches = (len(splits) // batch_size) + 1
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(0, len(splits), batch_size):
                batch = splits[i : i + batch_size]
                vectorstore.add_documents(batch)
                
                # Update UI and wait to let the Google API cool down
                current_batch = (i // batch_size) + 1
                progress_bar.progress(current_batch / total_batches)
                status_text.text(f"Embedding batch {current_batch} of {total_batches}... (Throttling API)")
                
                time.sleep(3) # 3-second delay prevents the 429 Quota Error
                
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            # --- 4. MODERN LCEL PIPELINE ---
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
            
            prompt = ChatPromptTemplate.from_template(
                "You are an academic research assistant. Use the following retrieved context "
                "to answer the question. If you don't know the answer, say so.\n\n"
                "Context: {context}\n\nQuestion: {question}"
            )
            
            # Helper function to format the retrieved documents
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)

            # The modern LCEL Chain
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            st.success("Document processed! Vector embeddings created.")

            # --- 5. QUERY INTERFACE ---
            user_query = st.text_input("Ask a question about the paper:")
            
            if user_query:
                with st.spinner("Searching contextual embeddings..."):
                    # Invoke the new LCEL chain
                    answer = rag_chain.invoke(user_query)
                    
                    st.markdown("### Answer:")
                    st.write(answer)
                    
                    # Fetch and show context directly from retriever for transparency
                    retrieved_docs = retriever.invoke(user_query)
                    with st.expander("View Retrieved Context (Factual Grounding)"):
                        for i, doc in enumerate(retrieved_docs):
                            st.info(f"Chunk {i+1}: {doc.page_content}")

else:
    st.warning("Please enter your Google API Key in the sidebar to begin.")