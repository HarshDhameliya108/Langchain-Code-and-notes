# with open source model

# from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
# import os
# from langchain_core.prompts import PromptTemplate

# os.environ['HF_HOME'] = 'D:/huggingface_cache'

# llm = HuggingFacePipeline.from_model_id(
#   model_id='Qwen/Qwen3-0.6B',
#   task='text-generation',
#   pipeline_kwargs=dict(
#     temperature=0.5,
#     max_new_tokens=150,
#     do_sample=True,
#     return_full_text=False
#   )
# )

# model = ChatHuggingFace(llm=llm)

# template1 = PromptTemplate(
#   template="Write a detailed report on {topic}",
#   input_types={'topic': str}
# )

# template2 = PromptTemplate(
#   template="Write a 5 line summary on the given text. /n {text}",
#   input_types={'text': str}
# )

# prompt1 = template1.invoke({'topic': "Black Hole"})

# result = model.invoke(prompt1)

# prompt2 = template2.invoke({'text': result.content})

# result2 = model.invoke(prompt2)

# print(result2.content)

# Output - Okay, the user wants a 5-line summary of the text about black holes. Let me start by breaking down the key points. Black holes are regions of space where gravity is so strong that nothing can escape, not even light. They are formed by the collapse of massive stars. The main types include supermassive black holes and non-massive ones like neutron stars. Observations include their presence in galaxies and their effects on nearby matter. Their significance is huge, influencing our understanding of the universe. I need to make sure each line is concise and covers all main points without being too verbose. Let me check if I missed anything. Oh, the user might be looking for a clear summary, so I should structure it with each


# with groq model

# from langchain_groq import ChatGroq
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate

# load_dotenv()


# model = ChatGroq(model="openai/gpt-oss-20b")


# template1 = PromptTemplate(
#   template="Write a detailed report on {topic}",
#   input_types={'topic': str}
# )

# template2 = PromptTemplate(
#   template="Write a 5 line summary on the given text. /n {text}",
#   input_types={'text': str}
# )

# prompt1 = template1.invoke({'topic': "Black Hole"})

# result = model.invoke(prompt1)

# prompt2 = template2.invoke({'text': result.content})

# result2 = model.invoke(prompt2)

# print(result2.content)


# Output :- 
# Black holes are spacetime regions where gravity is so intense that light cannot escape, described by exact solutions of Einstein’s equations such as the Kerr–Newman metric.  
# They arise from stellar collapse, super‑massive seed growth, or primordial density fluctuations, and are grouped into stellar‑mass, intermediate‑mass, super‑massive, and exotic categories.  
# Observational evidence—X‑ray binaries, gravitational‑wave detections, and the Event Horizon Telescope’s shadow imaging—confirms their existence and key properties.  
# Theoretical implications connect black holes to quantum effects (Hawking radiation, information paradox) and cosmological evolution, making them laboratories for gravity and quantum mechanics.  
# Future prospects include next‑generation detectors, space‑based interferometry, and multi‑messenger observations that will probe black‑hole physics across all mass scales.


# with StrOutputParser

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


model = ChatGroq(model="openai/gpt-oss-20b")


template1 = PromptTemplate(
  template="Write a detailed report on {topic}",
  input_types={'topic': str}
)

template2 = PromptTemplate(
  template="Write a 5 line summary on the given text. /n {text}",
  input_types={'text': str}
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic' : 'black hole'})

print(result)


# Output :-
# **Summary**

# 1. Black holes are spacetime regions where gravity is so strong that nothing can escape, confirmed by observations such as the EHT image of M87* and LIGO/Virgo gravitational‑wave detections.  
# 2. They arise as vacuum solutions to Einstein’s field equations, with key metrics (Schwarzschild, Kerr, Reissner–Nordström, Kerr–Newman) and are fully described by mass, charge, and spin (no‑hair theorem).  
# 3. Formation channels include stellar‑mass collapse, intermediate‑mass runaway collisions, super‑massive rapid accretion or direct collapse, and primordial density fluctuations in the early universe.  
# 4. Physical phenomena—accretion disks, relativistic jets, tidal disruption events, and Hawking radiation—define their observable signatures and theoretical implications.  
# 5. Current research focuses on testing GR through ringdown signals, probing SMBH demographics, and exploring primordial black holes as dark matter candidates.
