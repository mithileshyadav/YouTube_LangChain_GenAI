from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

import os
from dotenv import load_dotenv
load_dotenv()

key = os.getenv("Hugging_Face_access_token")

llm = HuggingFacePipeline.from_model_id(model_id= "TinyLlama/TinyLlama-1.1B-Chat-v1.0", task = "text-generation")

model = ChatHuggingFace(llm = llm)

result = model.invoke("HI How are you? Tell me About India country.")


print(result.content)








