from dotenv import load_dotenv
import os
load_dotenv()
## getting the openai_api_key from the .env file
key = os.getenv("OPENAI_API_KEY")

## Importing the ChatModel of openai
from langchain_openai import ChatOpenAI

## creating an object of ChatOpenAI(Chat Model) class
chatModel = ChatOpenAI(model_name = "gpt-3.5-turbo", temperature = 0.2, openai_api_key = key)

## Now i am going to invode the my query
result = chatModel.invoke("Hi")
print(result.content)


## stream()
for chunk in chatModel.stream("मुझे AI के बारे में बताओ"):
    print(chunk.content, end="", flush=True)


## batch()
inputs = [
    "भारत की राजधानी क्या है?",
    "USA की राजधानी क्या है?",
    "France की राजधानी क्या है?"
]
responses = chatModel.batch(inputs)
for res in responses:
    print(res.content)




