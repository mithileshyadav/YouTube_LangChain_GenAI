from dotenv import load_dotenv
load_dotenv()
import os
key = os.getenv("OPENAI_API_KEY")
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from langchain_openai import OpenAIEmbeddings
## object creation of OpenAIEmbeddings
embed_obj = OpenAIEmbeddings(model = "text-embedding-3-small", api_key= key, dimensions = 1000)

emp_car_info = [
    "Mithilesh Yadav is a Senior Software Engineer and his car number is UP 60 AQ 2091 and mobile number is 9140072616",
    "Ramacharya Shukla is a Manager and his car number is UP 65 AZ 1212 and mobile number is 1234567890",
    "Archana Sharma is an Associate Manager and her car number is UP 16 AA 8765 and mobile number is 8976509871",
    "Vikrant Mittal is a Manager and his car number is UP 15 AZ 9076 and mobile number is 5697812546"
]
xyz_vector = embed_obj.embed_documents(emp_car_info)

user_query = "UP 65 AZ 1212"
user_query_vector = embed_obj.embed_query(user_query)

scores = cosine_similarity([user_query_vector], xyz_vector)
print(scores)

top_rank =np.argmax(scores)
print(emp_car_info[top_rank])
print("Max match: ", scores[0][top_rank])
