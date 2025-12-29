"""
Comparison of three RAG methods: TF-IDF, BM25, FAISS vector retrieval
Using LangChain framework and ChatOpenAI
Support for index persistence
"""

import os
import pickle
import hashlib
from typing import List, Dict, Any
from pathlib import Path
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers import TFIDFRetriever
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# System prompt
SYSTEM_PROMPT = """
**You are a biomedical question-answering expert specializing in metabolites, diseases, and biochemical concentration data.**

Please answer the user's question **based solely on the provided hierarchical medical knowledge base**, following the rules below:

1.   **Use only the information from the knowledge base.  ** Do not add or fabricate any content beyond what is provided.
2.   **If relevant information is missing, clearly state "No relevant information provided.  "** Avoid speculation or assumptions.
3.   Your response should be **accurate, professional, and easy to understand**, targeting users with a medical or research background.
4.   If the knowledge base contains **specific data, numerical values, or research findings**, you may cite them appropriately to support your response.
5.   If literature references are included in the knowledge base, **explicitly cite them** in your response .
6.   **Avoid phrases like** "Based on the knowledge base," "From the provided information," or "It can be seen that."   Instead, state the facts directly and clearly.


**Recommendation**: Present your answer in **structured paragraphs or bullet points** to enhance readability and facilitate quick access to key information.
"""


def get_user_prompt_template() -> str:
    """Get user prompt template"""
    return """
**User Question:**  
    {question}

Please answer the question using the medical knowledge base information.
**Only use the information provided in the knowledge base. Do not fabricate or infer any additional content.**

    {context}

**Important:**  
Make sure the response **does NOT** include any of the following phrases:  
"According to the knowledge base",  
"Based on the provided information",  
"As shown above", or similar expressions.  
Please state the facts directly.
"""


def tiktoken_len(text: str) -> int:
    """Calculate token count using tiktoken"""
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text, disallowed_special=())
    return len(tokens)


def get_file_hash(filepath: str) -> str:
    """Calculate MD5 hash of a file"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


class RAGSystem:
    """RAG System Base Class"""
    
    def __init__(
        self, 
        knowledge_base_path: str,
        chunk_size: int = 1200,
        chunk_overlap: int = 100,
        openai_api_key: str = None,
        openai_base_url: str = None,
        model_name: str = "gpt-4o-mini",
        cache_dir: str = "rag_cache"
    ):
        self.knowledge_base_path = knowledge_base_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        self.cache_dir = cache_dir
        
        # Create cache directory
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        
        # Calculate knowledge base file hash
        self.kb_hash = get_file_hash(knowledge_base_path)
        
        # Load documents
        self.documents = self._load_documents()
        
        # Split documents
        self.chunks = self._split_documents()
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            api_key=openai_api_key or os.getenv("OPENAI_API_KEY"),
            base_url=openai_base_url,
            temperature=0
        )
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("user", get_user_prompt_template())
        ])
    
    def _load_documents(self) -> str:
        """Load knowledge base documents"""
        with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _split_documents(self) -> List[str]:
        """Split documents into chunks"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=tiktoken_len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_text(self.documents)
        print(f"Documents split into {len(chunks)} chunks")
        return chunks
    
    def get_cache_path(self, suffix: str) -> str:
        """Get cache file path"""
        cache_name = f"{self.kb_hash}_{self.chunk_size}_{self.chunk_overlap}_{suffix}"
        return os.path.join(self.cache_dir, cache_name)
    
    def format_docs(self, docs) -> str:
        """Format retrieved documents"""
        return "\n\n".join(doc.page_content if hasattr(doc, 'page_content') else doc for doc in docs)
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Query interface, to be implemented in subclasses"""
        raise NotImplementedError


class TFIDFRAGSystem(RAGSystem):
    """RAG System based on TF-IDF"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        cache_path = self.get_cache_path("tfidf.pkl")
        
        # Try loading from cache
        if os.path.exists(cache_path):
            print(f"Loading TF-IDF retriever from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                self.retriever = pickle.load(f)
            print("TF-IDF retriever loaded")
        else:
            print("Initializing TF-IDF retriever...")
            self.retriever = TFIDFRetriever.from_texts(self.chunks)
            # Save to cache
            with open(cache_path, 'wb') as f:
                pickle.dump(self.retriever, f)
            print(f"TF-IDF retriever initialized and cached to: {cache_path}")
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Retrieve and generate answer using TF-IDF"""
        # Set number of returned documents
        self.retriever.k = k
        
        # Create RAG chain
        rag_chain = (
            {"context": self.retriever | self.format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Get retrieval results
        retrieved_docs = self.retriever.invoke(question)
        
        # Generate answer
        answer = rag_chain.invoke(question)
        
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": [doc.page_content if hasattr(doc, 'page_content') else doc for doc in retrieved_docs],
            "num_chunks": len(retrieved_docs)
        }


class BM25RAGSystem(RAGSystem):
    """RAG System based on BM25"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        cache_path = self.get_cache_path("bm25.pkl")
        
        # Try loading from cache
        if os.path.exists(cache_path):
            print(f"Loading BM25 retriever from cache: {cache_path}")
            with open(cache_path, 'rb') as f:
                self.retriever = pickle.load(f)
            print("BM25 retriever loaded")
        else:
            print("Initializing BM25 retriever...")
            self.retriever = BM25Retriever.from_texts(self.chunks)
            # Save to cache
            with open(cache_path, 'wb') as f:
                pickle.dump(self.retriever, f)
            print(f"BM25 retriever initialized and cached to: {cache_path}")
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Retrieve and generate answer using BM25"""
        # Set number of returned documents
        self.retriever.k = k
        
        # Create RAG chain
        rag_chain = (
            {"context": self.retriever | self.format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Get retrieval results
        retrieved_docs = self.retriever.invoke(question)
        
        # Generate answer
        answer = rag_chain.invoke(question)
        
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": [doc.page_content if hasattr(doc, 'page_content') else doc for doc in retrieved_docs],
            "num_chunks": len(retrieved_docs)
        }


class FAISSRAGSystem(RAGSystem):
    """RAG System based on FAISS vector retrieval"""
    
    def __init__(self, *args, embedding_model: str = "/mnt/e/code/pythonProject/models/BAAI/bge-m3", **kwargs):
        super().__init__(*args, **kwargs)
        self.embedding_model = embedding_model
        
        cache_path = self.get_cache_path("faiss_index")
        
        # Initialize embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Try loading from cache
        if os.path.exists(cache_path):
            print(f"Loading FAISS vector store from cache: {cache_path}")
            self.vectorstore = FAISS.load_local(
                cache_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print("FAISS vector store loaded")
        else:
            print(f"Initializing FAISS vector store, using embedding model: {embedding_model}...")
            # Create FAISS vector store
            self.vectorstore = FAISS.from_texts(
                texts=self.chunks,
                embedding=self.embeddings
            )
            # Save to cache
            self.vectorstore.save_local(cache_path)
            print(f"FAISS vector store initialized and cached to: {cache_path}")
        
        self.retriever = self.vectorstore.as_retriever()
    
    def query(self, question: str, k: int = 3) -> Dict[str, Any]:
        """Retrieve and generate answer using FAISS"""
        # Set number of returned documents
        self.retriever.search_kwargs = {"k": k}
        
        # Create RAG chain
        rag_chain = (
            {"context": self.retriever | self.format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Get retrieval results
        retrieved_docs = self.retriever.invoke(question)
        
        # Generate answer
        answer = rag_chain.invoke(question)
        
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": [doc.page_content if hasattr(doc, 'page_content') else doc for doc in retrieved_docs],
            "num_chunks": len(retrieved_docs)
        }


def compare_rag_systems(
    knowledge_base_path: str,
    question: str,
    model_name: str = "qwen-turbo",
    openai_api_key: str = None,
    openai_base_url: str = None,
    k: int = 3
):
    """Compare results of three RAG systems"""
    
    print("=" * 80)
    print("Starting initialization of three RAG systems...")
    print("=" * 80)
    
    # Initialize three systems
    print("\n1. Initializing TF-IDF RAG System")
    tfidf_system = TFIDFRAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        model_name=model_name,
        openai_base_url=openai_base_url
    )
    
    print("\n2. Initializing BM25 RAG System")
    bm25_system = BM25RAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        model_name=model_name,
        openai_base_url=openai_base_url
    )
    
    print("\n3. Initializing FAISS RAG System")
    faiss_system = FAISSRAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        model_name=model_name
    )
    
    print("\n" + "=" * 80)
    print(f"Question: {question}")
    print("=" * 80)
    
    # Query three systems
    systems = {
        "TF-IDF": tfidf_system,
        "BM25": bm25_system,
        "FAISS": faiss_system
    }
    
    results = {}
    for name, system in systems.items():
        print(f"\n{'=' * 80}")
        print(f"Querying using {name} system...")
        print(f"{'=' * 80}")
        
        result = system.query(question, k=k)
        results[name] = result
        
        print(f"\n[{name} Retrieval Results]")
        print(f"Retrieved {result['num_chunks']} relevant document chunks")
        print(f"\n[{name} Generated Answer]")
        print(result['answer'])
        print(f"\n{'=' * 80}")
    
    return results


if __name__ == "__main__":
    # Example usage
    knowledge_base_path = "/mnt/e/code/pythonProject/project/jifei/paper/MetaRAG/new/data/processed_data/sweat_metabolites_top3_only.txt"
    
    # Test question
    test_question = "What is the normal concentration of Creatine in blood?"
    
    # Run comparison
    results = compare_rag_systems(
        knowledge_base_path=knowledge_base_path,
        question=test_question,
        openai_api_key="",
        model_name="qwen-turbo",
        openai_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # Can be modified to custom base_url
        k=3
    )
