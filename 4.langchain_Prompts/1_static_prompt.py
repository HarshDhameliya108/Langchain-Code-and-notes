from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
import streamlit as st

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


st.header('Research Tool')

user_input = st.text_input('Enter your prompt')

if st.button('Summarize'):
  result = model.invoke(user_input)
  st.write(result.content)