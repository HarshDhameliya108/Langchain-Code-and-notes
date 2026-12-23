from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

class Feedback(BaseModel):

  sentiment : Literal['positive', 'negative'] = Field(description='Give the sentiment for this feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
  template='Identify weather the given feedback in positive or negative \n {feedback} \n {format_instruction}',
  input_variables=['feedback'],
  partial_variables={'format_instruction': parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

# print(classifier_chain.invoke({'feedback':  " this phone is terrible"}))

prompt2 = PromptTemplate(
  template = 'write an appropriate response to this positive feedback \n {feedback}',
  input_variables=['feedback']
)

prompt3 = PromptTemplate(
  template = 'write an appropriate response to this negative feedback \n {feedback}',
  input_variables=['feedback']
)

branch_chain = RunnableBranch(
  (lambda x:x.sentiment == "positive", prompt2 | model | parser),
  (lambda x:x.sentiment == "negative", prompt3 | model | parser),
  RunnableLambda(lambda x : "could not find the sentiment")
)

chain = classifier_chain | branch_chain

print(chain.invoke({"feedback" : "This phone is wonderfull"}))



