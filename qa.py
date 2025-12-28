# from langchain_huggingface import (
#     HuggingFaceEmbeddings,
#     HuggingFacePipeline,
# )
# from langchain_community.vectorstores import FAISS
# from langchain_classic.chains import RetrievalQA
# from dotenv import load_dotenv
# from transformers import pipeline

# # Load environment variables (optional, e.g. HF_API_TOKEN if you later use private models)
# load_dotenv()

# # Load embeddings
# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# # Load vector DB (safe because this is your own local file)
# vector_db = FAISS.load_local(
#     "vector_db",
#     embeddings,
#     allow_dangerous_deserialization=True,
# )

# # Retriever
# retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# # Hugging Face LLM via local Transformers pipeline (no HF endpoint needed)
# model_id = "google/flan-t5-base"
# hf_pipe = pipeline("text2text-generation", model=model_id, tokenizer=model_id)
# llm = HuggingFacePipeline(pipeline=hf_pipe)

# # QA Chain
# qa_chain = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=retriever
# )

# # Ask question
# query = input("Ask your question: ")
# result = qa_chain.invoke({"query": query})
# answer = result.get("result", result)

# print("\nAnswer:\n", answer)

# print("\nAnswer:\n", answer)

# # ================= RLHF Extension =================
# rating = int(input("\nRate this answer (1-5): "))

# # Step 1: Log feedback
# collect_feedback(query, answer, rating)

# # Step 2: Compute reward
# reward = compute_reward(rating)
# print("🎯 Reward Score:", reward)

# # Step 3: Optimize prompts for future answers
# base_prompt = "Answer based only on provided notes."
# optimized_prompt = optimize_prompt(base_prompt, reward)

# print("\n✨ New Optimized Prompt for future responses:\n", optimized_prompt)
# # ==================================================






















from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFacePipeline,
)
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
from transformers import pipeline

# RLHF Imports
from feedback import collect_feedback
from reward_model import compute_reward
from rlhf_loop import optimize_prompt

# Load environment variables (only needed if using private HF models)
load_dotenv()

# Load embeddings (must match ingest.py)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Vector DB generated during ingestion
vector_db = FAISS.load_local(
    "vector_db",
    embeddings,
    allow_dangerous_deserialization=True,
)

# Retriever (top-3 best matches)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# Hugging Face LLM (local pipeline)
model_id = "google/flan-t5-base"
hf_pipe = pipeline(
    "text2text-generation",
    model=model_id,
    tokenizer=model_id,
    max_length=512
)
llm = HuggingFacePipeline(pipeline=hf_pipe)

# RAG QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# User Question
query = input("Ask your question: ")

# Get Answer from RAG
result = qa_chain.invoke({"query": query})
answer = result.get("result", result)

print("\n📘 Answer from Notes:\n")
print(answer)

# ================= RLHF Extension =================
rating = int(input("\nRate this answer (1-5): "))

# Step 1 — Log feedback
collect_feedback(query, answer, rating)

# Step 2 — Calculate reward score
reward = compute_reward(rating)
print("🎯 Reward Score:", reward)

# Step 3 — Improve prompt for future answers
base_prompt = "Answer based only on provided notes."
optimized_prompt = optimize_prompt(base_prompt, reward)

print("\n✨ Optimized Prompt for future:\n", optimized_prompt)
# ==================================================
