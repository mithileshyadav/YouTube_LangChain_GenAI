from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("OPENAI_API_KEY")

## Going to create an object of ChatOpenAI class
chatmodel = ChatOpenAI(model= "gpt-3.5-turbo", api_key= key)

## chat invoke
result = chatmodel.invoke("Write a poem on music.")
print(result.content)

## Chat streame 
for chunk in  chatmodel.stream("Write a poem on music."):
    print(chunk.content, end= " ", flush= True)

## Chat Batch()
question = [ 
    "What is the capital of India?"
    "What is the capital of Sri lanka?"
    "What is the capital of America?"
    "What is the capital of Russia?"
]

resposne =  chatmodel.batch(question)
for result in resposne:
    print(result.content)



