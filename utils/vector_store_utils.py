import os
import uuid
import torch
from typing import Optional, List, Dict, Any

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Assume config.py is in the root directory, adjust reference based on actual location
from config import Config

class VectorStoreUtils:
    def __init__(self, persist_directory: str, collection_name: str = "default", embedding=None):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Prefer passed embedding, otherwise initialize default model
        self.embedding = embedding or HuggingFaceEmbeddings(
            model_name=Config.get("EMBEDDING_MODEL_PATH") or "BAAI/bge-base-zh",
            model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        os.makedirs(persist_directory, exist_ok=True)

        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=self.embedding
        )

    def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> List[str]:
        """
        Add texts to vector store.
        """
        if not texts:
            return []
            
        metadatas = metadatas or [{} for _ in texts]
        ids = [str(uuid.uuid4()) for _ in texts]
        
        # Chroma usually handles batching internally, but it's safer to slice at the upper layer, handled by Retriever
        self.vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return ids

    def delete_document(self, doc_id: str):
        """
        Delete document by ID.
        """
        self.vectorstore.delete([doc_id])

    def search(
        self,
        query: str,
        k: int = 4,
        with_score: bool = False,
        level_filter: Optional[int] = None,
        filter_dict: Optional[dict] = None
    ):
        """
        Args:
            query: Query text.
            k: Number of results to return.
            with_score: Whether to return similarity scores.
            level_filter: (Optional) Filter by level field.
            filter_dict: (Optional) Additional metadata filter conditions.
        """
        filter_param = {}
        if level_filter is not None:
            filter_param["level"] = level_filter
        if filter_dict:
            filter_param.update(filter_dict)
        
        # If filter_param is empty, must pass None, otherwise Chroma will error
        where_filter = filter_param if filter_param else None

        # Fetch k*5 candidates to prevent insufficient quantity after filtering
        fetch_k = k * 5

        if with_score:
            results = self.vectorstore.similarity_search_with_score(
                query,
                k=fetch_k,
                filter=where_filter
            )
            return results[:k]
        else:
            results = self.vectorstore.similarity_search(
                query,
                k=fetch_k,
                filter=where_filter
            )
            return results[:k]

    def get_stats(self) -> Dict[str, Any]:
        """
        Get vector store statistics.
        Note: Chroma usually needs to access the collection object directly to get the count.
        """
        try:
            # collection is a private attribute under Chroma instance, or obtained via get
            # Can call _collection directly under langchain_chroma encapsulation
            count = self.vectorstore._collection.count()
            return {
                'total_documents': count,
                'collection_name': self.collection_name,
                'persist_directory': self.persist_directory,
                'vector_store_type': 'chroma'
            }
        except Exception as e:
            return {
                'total_documents': 0,
                'error': str(e)
            }