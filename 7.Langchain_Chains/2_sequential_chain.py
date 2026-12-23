from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt1 = PromptTemplate(
  template="Write a detailed report on {topic}",
  input_variables=['topic']
)

prompt2 = PromptTemplate(
  template="Write a five point summary on the given text. \n {text}",
  input_variables=['text']
)

model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic': " Unemployment in India due to AI"})

print(result)

chain.get_graph().print_ascii()