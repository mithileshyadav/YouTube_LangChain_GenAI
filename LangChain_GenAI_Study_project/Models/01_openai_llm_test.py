from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

## Getting the OPENAI_API_KEY form the .env file
key = os.getenv("OPENAI_API_KEY")

## Create an object of OpenAI class and passing into api_key
llm = OpenAI(api_key= key)

## passing the llm model name and our input/question
llm_response = llm.responses.create(model="gpt-5.4", input="Add these numbers 23,23")
print(llm_response.output_text)

