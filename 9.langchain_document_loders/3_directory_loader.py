from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
  path="Books",
  glob="*.pdf",
  loader_cls=PyPDFLoader
)

# docs = loader.load()

# print(len(docs))

# print(docs[325].page_content)


# It has two problem it is taking too much time to load this pdfs and all pdfs are loading in memory at a time

# so we use lazy_load

# docs = loader.load()

# for document in docs:
#   print(document.metadata)

docs = loader.lazy_load()

for document in docs:
  print(document.metadata)

