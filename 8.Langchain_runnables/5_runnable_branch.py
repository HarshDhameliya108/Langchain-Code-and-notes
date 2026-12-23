from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableSequence, RunnableParallel, RunnableBranch, RunnablePassthrough

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = PromptTemplate(
  template = 'generate the detailed report on {topic}',
  input_variables=['topic']
)

parser = StrOutputParser()

report_chain_gen = RunnableSequence(prompt, model, parser)

prompt2 = PromptTemplate(
  template = 'summarize the following {text}',
  input_variables=['text']
)

branch_chain = RunnableBranch(
  (lambda x: len(x.split()) > 200, RunnableSequence(prompt2, model, parser)),
  RunnablePassthrough()
)


final_chain = RunnableSequence(report_chain_gen, branch_chain)

print(final_chain.invoke({'topic': 'Horse'}))