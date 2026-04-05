from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
load_dotenv()
import os
import numpy as np
key = os.getenv("OPENAI_API_KEY")
from sklearn.metrics.pairwise import cosine_similarity

## create OpenAIEmbeddings model object
embedding = OpenAIEmbeddings(model= "text-embedding-3-small", dimensions= 20)
my_docs = [
    "Udit Narayan was one of the most popular Bollywood playback singers in the 1990s.",
    "Alka Yagnik sang numerous hit songs in the 1990s and was a leading female playback singer.",
    "Kumar Sanu dominated the Bollywood charts in the 1990s with his melodious voice.",
    "Sonu Nigam started gaining fame in the 1990s as a versatile playback singer.",
    "Asha Bhosle continued her legendary singing career in the 1990s with many memorable songs."
]
## Going to convert our docs into embedding(Vector)
my_docs_embed_data = embedding.embed_documents(my_docs)
# print(my_docs_embed_data)
## Now i am going to searh the query query search in my_docs based upon consine similarity
user_query = "Who is Kumar Sanu?"
user_query_embed = embedding.embed_query(user_query)
scores = cosine_similarity([user_query_embed], my_docs_embed_data)
# Get top index
top_idx = np.argmax(scores)  # returns 2
# Access document
print("Top doc:", my_docs[top_idx])  
# Output: "Kumar Sanu dominated the Bollywood charts in the 1990s with his melodious voice."
print("Score:", scores[0][top_idx])  
# Output: 0.73239402



