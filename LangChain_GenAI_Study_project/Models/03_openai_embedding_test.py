from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("OPENAI_API_KEY")

from langchain_openai import OpenAIEmbeddings

## Creating an object of OpenAIEmbeddings
embed_obj = OpenAIEmbeddings(model = "text-embedding-3-small", api_key= key, dimensions = 2)

## call the embed_query()
# vector_cat =  embed_obj.embed_query("cat")
# print(vector_cat)


## Going to embed using embed_document
docs = [
    "Udit Narayan was one of the most popular Bollywood playback singers in the 1990s.",
    "Alka Yagnik sang numerous hit songs in the 1990s and was a leading female playback singer.",
    "Kumar Sanu dominated the Bollywood charts in the 1990s with his melodious voice.",
    "Sonu Nigam started gaining fame in the 1990s as a versatile playback singer.",
    "Asha Bhosle continued her legendary singing career in the 1990s with many memorable songs."
]

singer_vector = embed_obj.embed_documents("Mithilesh")
print(singer_vector)







