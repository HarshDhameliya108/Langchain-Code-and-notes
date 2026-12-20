# from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
# import os
# os.environ['HF_HOME'] = 'D:/huggingface_cache'

# llm = HuggingFacePipeline.from_model_id(
#   model_id='Qwen/Qwen3-0.6B',
#   task='text-generation',
#   pipeline_kwargs=dict(
#     temperature=0.5,
#     max_new_tokens=100,
#     do_sample=True,
#     return_full_text=False
#   )
# )

# model = ChatHuggingFace(llm=llm)

# chat_history = []

# while True:
#   user_input = input('You : ')
#   chat_history.append(user_input)
#   if user_input == 'exit':
#     break
#   result = model.invoke(chat_history)
#   chat_history.append(result.content)
#   print("AI :", result.content)

# print(chat_history)

# the problem is in chat history who is writting what done solution in module 5 and implementing it back here

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os
os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
  model_id='Qwen/Qwen3-0.6B',
  task='text-generation',
  pipeline_kwargs=dict(
    temperature=0.5,
    max_new_tokens=100,
    do_sample=True,
    return_full_text=False
  )
)

model = ChatHuggingFace(llm=llm)

chat_history = [
  SystemMessage(content="You are a helpful AI assistant")
]

while True:
  user_input = input('You : ')
  chat_history.append(HumanMessage(content=user_input))
  if user_input == 'exit':
    break
  result = model.invoke(chat_history)
  chat_history.append(AIMessage(content=result.content))
  print("AI :", result.content)

print(chat_history)