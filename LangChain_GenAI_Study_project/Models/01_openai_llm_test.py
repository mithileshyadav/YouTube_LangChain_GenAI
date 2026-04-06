from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("OPENAI_API_KEY")
from openai import OpenAI
openai_llm_obj = OpenAI(api_key= key)
result = openai_llm_obj.responses.create(model= "gpt-5.1", input= "What is the capital of India?")
print(result.output_text)