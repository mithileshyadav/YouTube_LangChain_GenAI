from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
import os
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
key = os.getenv("OPENAI_API_KEY")
import streamlit as st

## Creating an object of OpenAIEmbeddings class
embedding =  OpenAIEmbeddings(model= "text-embedding-3-small", api_key=key, dimensions=100)

# Multiple Documents are stored into list
document = [
    "Mithilesh Yadav is a Senior Software Engineer and his car number is UP 60 AQ 2091 and mobile number is 9140072616",
    "Ramacharya Shukla is a Manager and his car number is UP 65 AZ 1212 and mobile number is 1234567890",
    "Archana Sharma is an Associate Manager and her car number is UP 16 AA 8765 and mobile number is 8976509871",
    "Vikrant Mittal is a Manager and his car number is UP 15 AZ 9076 and mobile number is 5697812546"
]

document_embd =  embedding.embed_documents(document)

## UI User input
query = st.text_input("Enter Car Number:")
query = query.upper()
print(query)


if st.button("Search"):
    if not query:
        st.warning("Pleae Enter car number.")
        st.stop()

    else:
        user_query_embedding =  embedding.embed_query(query)
        ## find the similarity using Machine learning framework scikit-learn
        score =  cosine_similarity([user_query_embedding], document_embd)[0]

        ## Get the max/highet result
        top_match = np.argmax(score)
        # breakpoint()
        st.write(document[top_match])


