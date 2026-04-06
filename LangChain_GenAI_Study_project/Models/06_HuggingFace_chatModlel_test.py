from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("HuggingFace_Access_Token")

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline


llm_tiny = HuggingFacePipeline.from_model_id(model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0", task = "text-generation")

model = ChatHuggingFace(llm = llm_tiny)

result = model.invoke("What is capital of India?")

print(result.content)