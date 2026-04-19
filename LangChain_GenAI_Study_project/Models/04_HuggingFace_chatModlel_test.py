from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("HuggingFace_Access_Token")
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
llm_tiny = HuggingFacePipeline.from_model_id(model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0", task = "text-generation")
model = ChatHuggingFace(llm = llm_tiny)

## invoke() in HuggingFace
# result = model.invoke("What is capital of India?")
# print(result.content)

## Chat stream
# for chunk in  model.stream("Write a poem on music."):
#     print(chunk.content, end= " ", flush= True)

## Chat Batch()
# question = [ 
#     "What is the capital of India?"
#     "What is the capital of Sri lanka?"
#     "What is the capital of America?"
#     "What is the capital of Russia?"
# ]

# resposne =  model.batch(question)
# for result in resposne:
#     print(result.content)

