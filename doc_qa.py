import os
from dotenv import load_dotenv
                                                                                            
# Load API key from .env                                                                  
load_dotenv()
                                                                                            
# ============================================================
# STEP 1: Load documents from the documents/ folder                                       
# ============================================================                            
# Why: We need to read all text files so we can process them
# This is like picking up papers from a desk to read them

def load_documents(folder_path):                                                          
    """Read all .txt files from a folder and return their contents"""
    documents = []                                                                        
    for filename in os.listdir(folder_path):                                              
        if filename.endswith(".txt"):
            filepath = os.path.join(folder_path, filename)
            with open(filepath, "r") as f:
                text = f.read()                                                           
                documents.append({"text": text, "source": filename})
                print(f"  Loaded: {filename} ({len(text)} characters)")                   
    return documents

# ============================================================
# STEP 2: Split documents into chunks
# ============================================================
# Why: Documents can be very long. We split them into small pieces
# so we only send relevant pieces to the LLM, not the entire document.
# This saves tokens (money) and gives better answers.

def chunk_text(text, chunk_size=200, overlap=50):
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap  # overlap so we don't cut sentences
    return chunks

def chunk_documents(documents):
    """Chunk all documents and track which file each chunk came from"""
    all_chunks = []
    all_sources = []
    for doc in documents:
        chunks = chunk_text(doc["text"])
        for chunk in chunks:
            all_chunks.append(chunk)
            all_sources.append(doc["source"])
    print(f"  Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks, all_sources    

# ============================================================
# STEP 3: Store chunks in ChromaDB (Vector Database)
# ============================================================
# Why: ChromaDB converts text chunks into embeddings (numbers)
# and stores them. When you ask a question, it finds the most
# similar chunks by comparing numbers — this is "semantic search".
# "How many vacation days?" matches "Annual Leave: 24 days"
# even though the words are different.

import chromadb

def create_vector_store(chunks, sources):
    """Store chunks in ChromaDB with their embeddings"""
    client = chromadb.PersistentClient(path="./chroma_db")

    # Delete old collection if exists, create fresh
    try:
        client.delete_collection("documents")
    except:
        pass

    collection = client.create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"}  # use cosine similarity
    )

    # Add chunks to ChromaDB (it auto-generates embeddings)
    collection.add(
        documents=chunks,
        metadatas=[{"source": s} for s in sources],
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    print(f"  Stored {len(chunks)} chunks in ChromaDB")
    return collection

def search_documents(collection, query, n_results=3):
    """Search for chunks most similar to the query"""
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    return results["documents"][0], results["metadatas"][0]  

# ============================================================
# STEP 4: Ask LLM to answer using retrieved chunks
# ============================================================
# Why: We found the relevant chunks from our documents.
# Now we send those chunks + the user's question to the LLM.
# The LLM reads the chunks and answers based on YOUR data.
# This is the "Augmented Generation" part of RAG.

from groq import Groq

def ask_llm(question, chunks, sources):
    """Send question + relevant chunks to LLM and get answer"""
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        # Build context from retrieved chunks
        context = ""
        for i, chunk in enumerate(chunks):
            context += f"\n[Source: {sources[i]['source']}]\n{chunk}\n"

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_tokens=500,
            messages=[
                {
                    "role": "system",
                    "content": """You are a helpful assistant that answers questions based
ONLY on the provided context.
Rules:
- Only use information from the context below to answer
- If the answer is not in the context, say "I don't have this information in the
documents"
- Always mention which document the answer came from
- Keep answers concise and clear"""
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}"
                }
            ]
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Error: {e}"     

# ============================================================
# STEP 5: Main program — tie everything together
# ============================================================
# This is the RAG pipeline:
# Load documents → Chunk → Store in vector DB → Ask questions

if __name__ == "__main__":
    print("\n=== Document Q&A with RAG ===\n")

    # Step 1: Load documents
    print("[1] Loading documents...")
    docs = load_documents("./documents")

    # Step 2: Chunk documents
    print("\n[2] Chunking documents...")
    chunks, sources = chunk_documents(docs)

    # Step 3: Store in ChromaDB
    print("\n[3] Creating vector store...")
    collection = create_vector_store(chunks, sources)

    # Step 4: Interactive Q&A loop
    print("\n[4] Ready! Ask questions about your documents.")
    print("    Type 'quit' to exit.\n")

    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # Search for relevant chunks
        matched_chunks, matched_sources = search_documents(collection, question)

        # Show what ChromaDB found (debug)
        print("\n  --- ChromaDB Results ---")
        for i, chunk in enumerate(matched_chunks):
            print(f"  Chunk {i+1} [{matched_sources[i]['source']}]: {chunk[:100]}...")
        print("  ------------------------")

        # Ask LLM with the relevant chunks
        answer = ask_llm(question, matched_chunks, matched_sources)
        print(f"\nAI: {answer}\n")         