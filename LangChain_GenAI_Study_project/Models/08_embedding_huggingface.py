from langchain_huggingface import HuggingFaceEmbeddings
emb_object = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

vecotr_of_cat = emb_object.embed_query("cat")
print(vecotr_of_cat)
print("lenght of the vector: ", len(vecotr_of_cat))

