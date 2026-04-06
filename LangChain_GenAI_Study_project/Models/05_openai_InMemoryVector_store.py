from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("OPENAI_API_KEY")
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
## object creation of OpenAIEmbeddings
embed_obj = OpenAIEmbeddings(model = "text-embedding-3-small", api_key= key, dimensions = 1000)

emp_car_info = [
    "Mithilesh Yadav is a Senior Software Engineer and his car number is UP 60 AQ 2091 and mobile number is 9140072616",
    "Ramacharya Shukla is a Manager and his car number is UP 65 AZ 1212 and mobile number is 1234567890",
    "Archana Sharma is an Associate Manager and her car number is UP 16 AA 8765 and mobile number is 8976509871",
    "Vikrant Mittal is a Manager and his car number is UP 15 AZ 9076 and mobile number is 5697812546"
]

vectorstore= InMemoryVectorStore.from_texts(
    emp_car_info,
    embedding= embed_obj
    )

retriver = vectorstore.as_retriever()

result = retriver.invoke("UP 16 AA 8765")

print(result[0].page_content)


