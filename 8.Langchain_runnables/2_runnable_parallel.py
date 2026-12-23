from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableSequence, RunnableParallel

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt1 = PromptTemplate(
  template='Genereate a twiter content on {topic}',
  input_variables=['topic']
)

prompt2 = PromptTemplate(
  template='Genereate a Linkdin content on {topic}',
  input_variables=['topic']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
  'tweet' : RunnableSequence(prompt1, model, parser),
  'linkedin' : RunnableSequence(prompt2, model, parser)
})

result = parallel_chain.invoke({'topic':"ai"})

print(result)
print(result['tweet'])