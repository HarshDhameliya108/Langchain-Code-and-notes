from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
  template = 'Write a joke about {topic}',
  input_variables=['topic']
)


parser = StrOutputParser()

joke_chain_gen = RunnableSequence(prompt, model, parser)

prompt2 = PromptTemplate(
  template = 'Generate the explanation of the {topic}',
  input_variables=['topic']
)

parallel_chain = RunnableParallel({
  'joke' : RunnablePassthrough(),
  'explanation' : RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_chain_gen, parallel_chain)

print(final_chain.invoke({'topic': 'Horse'}))