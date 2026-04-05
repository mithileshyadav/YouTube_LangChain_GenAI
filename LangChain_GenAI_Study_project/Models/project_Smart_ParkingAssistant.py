# app.py

import streamlit as st
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
key = os.getenv("OPENAI_API_KEY")

st.title("🚗 Employee Car Information Checker (Hybrid Search)")

# Employee car info
emp_car_info = [
    "Mithilesh Yadav is a Senior Software Engineer and his car number is UP 60 AQ 2091 and mobile number is 9140072616",
    "Ramacharya Shukla is a Manager and his car number is UP 65 AZ 1212 and mobile number is 1234567890",
    "Archana Sharma is an Associate Manager and her car number is UP 16 AA 8765 and mobile number is 8976509871",
    "Vikrant Mittal is a Manager and his car number is UP 15 AZ 9076 and mobile number is 5697812546"
]

# Load embeddings (cache for speed)
@st.cache_resource
def load_embeddings():
    embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)
    doc_vectors = embedding.embed_documents(emp_car_info)
    return embedding, doc_vectors

embedding, docs_embedding = load_embeddings()

# User input
query = st.text_input("Enter Car Number or Ask a Question:")

if st.button("Search"):

    if not query:
        st.warning("⚠️ Please enter something")
        st.stop()

    query_upper = query.upper()

    # 1️⃣ Direct Car Number Search
    for doc in emp_car_info:
        if query_upper in doc:
            st.success("✅ Employee Found (Exact Match)")
            st.write(doc)
            st.stop()

    # 2️⃣ Embedding Semantic Search (if no exact match)
    query_embedding = embedding.embed_query(query)
    scores = cosine_similarity([query_embedding], docs_embedding)[0]

    top_idx = np.argmax(scores)
    top_score = scores[top_idx]
    threshold = 0.75

    st.write(f"🔍 Similarity Score: {top_score:.2f}")

    if top_score >= threshold:
        st.success("✅ Best Match Found (Semantic Search)")
        st.write(emp_car_info[top_idx])
    else:
        st.error("❌ Data not found (Out of scope)")