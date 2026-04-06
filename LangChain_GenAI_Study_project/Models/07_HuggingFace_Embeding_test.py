from langchain_huggingface import HuggingFaceEmbeddings
emd_obj = HuggingFaceEmbeddings(model_name ="sentence-transformers/all-MiniLM-L6-v2" , )

cat_vector = emd_obj.embed_query("Cat")

print(cat_vector)
