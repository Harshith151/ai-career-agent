import os
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

class ResumeRAG:
    def __init__(self, documents):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        self.chroma_client = chromadb.Client(
            settings=chromadb.Settings(
                persist_directory="./chroma_db",
                is_persistent=True
            )
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="resume_collection"
        )

        if self.collection.count() == 0:
            self._index_documents(documents)

    def _chunk_text(self, text, chunk_size=800, overlap=100):
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    def _get_embedding(self, text):
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def _index_documents(self, documents):
        chunks = self._chunk_text(documents)

        for i, chunk in enumerate(chunks):
            embedding = self._get_embedding(chunk)
            self.collection.add(
                ids=[str(i)],
                embeddings=[embedding],
                documents=[chunk]
            )

    def query(self, question, k=3):
        query_embedding = self._get_embedding(question)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )

        return "\n\n".join(results["documents"][0])