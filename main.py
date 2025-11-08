from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.vectorstores import FAISS
import schedule
import time
import os
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

# STEP 1: Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")


# STEP 2: Split documents


def load_and_split():
    loader = DirectoryLoader("data/", glob="**/*.txt")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(docs)

# STEP 3: Create or update FAISS vector DB


def update_vector_db():
    print("🧩 Updating vector database...")
    new_texts = load_and_split()
    new_db = FAISS.from_documents(new_texts, embeddings)
    if os.path.exists("vector_db"):
        existing_db = FAISS.load_local(
            "vector_db", embeddings, allow_dangerous_deserialization=True)
        existing_db.merge_from(new_db)
        existing_db.save_local("vector_db")
    else:
        new_db.save_local("vector_db")
    print("✅ Vector database updated successfully!")


# STEP 4: Schedule automatic updates
# For demo, runs every 10 seconds
schedule.every(10).seconds.do(update_vector_db)

print("🚀 Dynamic update system running...")
while True:
    schedule.run_pending()
    time.sleep(5)
