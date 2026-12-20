from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id='Qwen/Qwen3-0.6B',
  task='text-generation',
  pipeline_kwargs=dict(
    temperature=0.1,
    max_new_tokens=100
  )
)

model = ChatHuggingFace(llm = llm)

messages = [
  SystemMessage(content='You are a helpful assistant'),
  HumanMessage(content='Tell  me about LangChain')
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)