from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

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

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = load_prompt('template.json')

# fill the placeholders

# prompt = template.invoke({
#   'paper_input' : paper_input,
#   'style_input' : style_input,
#   'length_input' : length_input
# })

# if st.button('Summarize'):
#   result = model.invoke(prompt)
#   st.write(result.content)


# we can also create chain for this kind of tasks

if st.button('Summarize'):
  chain = template | model
  result = chain.invoke({
  'paper_input' : paper_input,
  'style_input' : style_input,
  'length_input' : length_input
  })
  st.write(result.content)