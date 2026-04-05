from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
load_dotenv()

key = os.getenv("OPENAI_API_KEY")
embedding = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions = 1, api_key= key)

""" Now i am going to try the embedding for sinle character with single dimensions """
## It will take string not list of string and return 1D list of vector 
# result = embedding.embed_query("Cat")
# print(result)

# """ Now for Multiple documents """
docs = ["Hello i am mithilesh yadav.",
        "Today is Hanuman jayanti",
        "this is GenAI Class"]
## embed_documents take a list of document if you pass directly text then each character will embed return n D 
embd_docs = embedding.embed_documents(docs)
print(embd_docs)






