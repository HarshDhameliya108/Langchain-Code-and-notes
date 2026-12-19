from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-small', dimensions=32)

documents = [
  "Delhi is the capital of India",
  "My name is Harsh Dhameliya",
  "My fater is a very great man"
]

result = embedding.embed_documents(documents)

print(str(result))