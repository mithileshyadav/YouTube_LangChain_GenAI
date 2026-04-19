from langchain_huggingface import HuggingFaceEmbeddings
emd_obj = HuggingFaceEmbeddings(model_name ="sentence-transformers/all-MiniLM-L6-v2" , )

## Going to embed using embed_query
# cat_vector = emd_obj.embed_query("Cat")
# print(cat_vector)

## Going to embed using embed_document
docs = [
    "Udit Narayan was one of the most popular Bollywood playback singers in the 1990s.",
    "Alka Yagnik sang numerous hit songs in the 1990s and was a leading female playback singer.",
    "Kumar Sanu dominated the Bollywood charts in the 1990s with his melodious voice.",
    "Sonu Nigam started gaining fame in the 1990s as a versatile playback singer.",
    "Asha Bhosle continued her legendary singing career in the 1990s with many memorable songs."
]

singer_vector = emd_obj.embed_documents(docs)
print(singer_vector)

for vec in singer_vector:
    print(len(vec), end= " ++++++++++ ")
