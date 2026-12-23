from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableParallel

load_dotenv()

model1 = ChatGroq(model="qwen/qwen3.8-27b")
model2 = ChatGroq(model="openai/gpt-oss-20b")

Prompt1 = PromptTemplate(
  template='Give me the five point summary notes of the given text such that i can answer mcq questions on it. \n {text}',
  input_variables=['text']
)

Prompt2 = PromptTemplate(
  template='Give me 5 mcq question on the given text. \n {text}',
  input_variables=['text']
)

Prompt3 = PromptTemplate(
  template='Merge the given notes and quiz provided below. \n {notes} and {quiz}',
  input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

Parallel_chain = RunnableParallel({
  'notes': Prompt1 | model1 | parser,
  'quiz': Prompt2 | model2 | parser
})

merge_chain = Prompt3 | model1 | parser

chain = Parallel_chain | merge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""

result = chain.invoke({'text': text})

print(result)

chain.get_graph().print_ascii()
