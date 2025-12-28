from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load PDF
loader = PyPDFLoader("data/MySQL Handbook.pdf")
documents = loader.load()

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

# Hugging Face embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store vectors
vector_db = FAISS.from_documents(chunks, embeddings)
vector_db.save_local("vector_db")

# Note: Avoid using emoji in console output on Windows cp1252 terminals to prevent UnicodeEncodeError.
print("Vector DB created using Hugging Face embeddings")