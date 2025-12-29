import os
import json
import pickle
import uuid
import time
import gc
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
import torch
from config import Config


class FAISSVectorStoreUtils:
    """FAISS-based vector storage utility: Embedding can use GPU, FAISS fixed on CPU; supports IVF delayed training preventing nx < nlist."""

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "default",
        embedding=None,
        use_gpu: bool = False,                 # Keep parameter for compatibility, but this implementation forces FAISS on CPU
        save_threshold: int = 10000,
        index_type: str = "ivf",
        target_nlist: int = 2048,              # Target nlist, for IVF
        min_train_factor: int = 10             # Minimum training sample factor: train at least >= min_train_factor * nlist
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.save_threshold = save_threshold
        self.index_type = index_type  # Index type: ivf, hnsw, flat

        # --- Fix FAISS to use CPU ---
        self.use_gpu = False
        self.gpu_available = False

        # Embedding can use GPU (if available)
        self.embedding = embedding or HuggingFaceEmbeddings(
            model_name=Config.get("EMBEDDING_MODEL_PATH") or "BAAI/bge-base-zh",
            model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        os.makedirs(persist_directory, exist_ok=True)

        self.index = None
        self.metadatas: Dict[str, dict] = {}
        self.id_to_index: Dict[str, int] = {}
        self.index_to_id: Dict[int, str] = {}
        self.dimension: Optional[int] = None
        self.current_index = 0
        self.current_index = 0
        # Delayed save counter (controls disk write frequency)
        self.pending_saves = 0

        self.index_file = os.path.join(persist_directory, f"{collection_name}.faiss")
        self.metadata_file = os.path.join(persist_directory, f"{collection_name}_metadata.json")
        self.mapping_file = os.path.join(persist_directory, f"{collection_name}_mapping.pkl")

        # Performance monitoring
        self.stats = {
            'total_added': 0,
            'total_saves': 0,
            'last_save_time': 0,
            'memory_usage': 0
        }

        # IVF training buffer and threshold
        self._target_nlist = int(target_nlist)
        self._min_train_factor = int(min_train_factor)
        self._train_buffer: List[np.ndarray] = []           # Embedding batch for training
        self._train_meta_buffer: List[tuple] = []           # (texts, metadatas, doc_ids) batch
        self._trained = False

        self._load_index()

    # --------------------------- Index Init/Load/Save ---------------------------

    def _init_index(self, dimension: int):
        """Initialize FAISS index (fixed on CPU)."""
        self.dimension = dimension

        if self.index_type == "ivf":
            nlist = max(1, int(self._target_nlist))
            quantizer = faiss.IndexFlatIP(dimension)
            cpu_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            print(f"Using IVF index, target cluster centers: {nlist}")
        elif self.index_type == "hnsw":
            cpu_index = faiss.IndexHNSWFlat(dimension, 32)
            print("Using HNSW index")
        else:
            cpu_index = faiss.IndexFlatIP(dimension)
            print("Using Flat index")

        # Fix to CPU
        self.index = cpu_index
        print("Using CPU version FAISS")
        print(f"Initializing FAISS index, dimension: {dimension}")

    def _load_index(self):
        """Load existing FAISS index (CPU)."""
        try:
            if os.path.exists(self.index_file):
                print(f"Loading existing FAISS index: {self.index_file}")
                cpu_index = faiss.read_index(self.index_file)
                self.dimension = cpu_index.d
                self.index = cpu_index

                if os.path.exists(self.metadata_file):
                    with open(self.metadata_file, 'r', encoding='utf-8') as f:
                        self.metadatas = json.load(f)

                if os.path.exists(self.mapping_file):
                    with open(self.mapping_file, 'rb') as f:
                        mapping_data = pickle.load(f)
                        self.id_to_index = mapping_data.get('id_to_index', {})
                        self.index_to_id = mapping_data.get('index_to_id', {})
                        self.current_index = mapping_data.get('current_index', 0)

                print(f"FAISS index loaded, dimension: {self.dimension}, document count: {len(self.metadatas)}")
        except Exception as e:
            print(f"Failed to load FAISS index: {e}, will create new index")
            self.index = None

    def _should_save(self) -> bool:
        """Determine if index needs to be saved"""
        return (self.pending_saves >= self.save_threshold or
                time.time() - self.stats['last_save_time'] > 300)  # Force save every 5 minutes

    def _save_index(self, force: bool = False):
        """Save index to disk (CPU)."""
        if not force and not self._should_save():
            return

        try:
            if self.index is not None:
                start_time = time.time()

                # Save directly with CPU
                faiss.write_index(self.index, self.index_file)

                with open(self.metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(self.metadatas, f, ensure_ascii=False, indent=2)

                mapping_data = {
                    'id_to_index': self.id_to_index,
                    'index_to_id': self.index_to_id,
                    'current_index': self.current_index
                }
                with open(self.mapping_file, 'wb') as f:
                    pickle.dump(mapping_data, f)

                self.pending_saves = 0
                self.stats['total_saves'] += 1
                self.stats['last_save_time'] = time.time()

                save_time = time.time() - start_time
                print(f"Index saved, processed in: {save_time:.2f}s")

                # Clear memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        except Exception as e:
            print(f"Failed to save FAISS index: {e}")
            print("Suggest checking:")
            print("1. Disk space sufficiency")
            print("2. Correct file permissions")
            print("3. FAISS version compatibility")

    # --------------------------- Public Interface ---------------------------

    def add_documents(self, texts: List[str], metadatas: List[dict] = None) -> List[str]:
        if not texts:
            return []

        metadatas = metadatas or [{}] * len(texts)
        start_time = time.time()

        print(f"Generating vectors for {len(texts)} documents...")
        embeddings = self.embedding.embed_documents(texts)
        embeddings = np.array(embeddings, dtype=np.float32)

        if self.index is None:
            self._init_index(embeddings.shape[1])

        doc_ids = [str(uuid.uuid4()) for _ in texts]

        # --------------- Training Strategy: Remove delayed training, train in real-time and write ---------------
        if self.index_type == "ivf":
            nlist = self.index.nlist
            # If input is not trained, train directly with this batch (reduce nlist if batch is insufficient)
            if not self.index.is_trained:
                train_mat = embeddings
                if train_mat.shape[0] < nlist:
                    new_nlist = max(1, train_mat.shape[0])
                    print(f"Real-time training: Insufficient samples, rebuilding index nlist {nlist} -> {new_nlist}")
                    quantizer = faiss.IndexFlatIP(self.dimension)
                    self.index = faiss.IndexIVFFlat(quantizer, self.dimension, new_nlist, faiss.METRIC_INNER_PRODUCT)
                print("Training IVF index in real-time...")
                self.index.train(train_mat)
                self._trained = True

            # Add this batch directly
            self.index.add(embeddings)
            for i, (doc_id, text, metadata) in enumerate(zip(doc_ids, texts, metadatas)):
                faiss_index = self.current_index + i
                self.metadatas[doc_id] = {'text': text, **metadata}
                self.id_to_index[doc_id] = faiss_index
                self.index_to_id[faiss_index] = doc_id
            self.current_index += len(texts)

        else:
            # Non-IVF (HNSW/Flat): No training needed, add directly
            self.index.add(embeddings)
            for i, (doc_id, text, metadata) in enumerate(zip(doc_ids, texts, metadatas)):
                faiss_index = self.current_index + i
                self.metadatas[doc_id] = {'text': text, **metadata}
                self.id_to_index[doc_id] = faiss_index
                self.index_to_id[faiss_index] = doc_id
            self.current_index += len(texts)

        self.pending_saves += len(texts)
        self.stats['total_added'] += len(texts)

        # Real-time/Threshold save
        self._save_index()

        processing_time = time.time() - start_time
        print(f"Added {len(texts)} documents, processed in: {processing_time:.2f}s")

        # Update memory usage statistics (reflected if Embedding uses GPU)
        if torch.cuda.is_available():
            self.stats['memory_usage'] = torch.cuda.memory_allocated() / 1024**3  # GB

        return doc_ids

    def search(self, query: str, k: int = 4, with_score: bool = False, level_filter: Optional[int] = None) -> List[Document]:
        if self.index is None or self.index.ntotal == 0:
            return []

        query_embedding = self.embedding.embed_query(query)
        query_vector = np.array([query_embedding], dtype=np.float32)

        # Adaptive search range setting
        initial_search_k = k * 3
        max_search_k = self.index.ntotal
        current_search_k = initial_search_k
        
        # IVF Adaptive nprobe expansion (cover all inverted lists if necessary)
        is_ivf = hasattr(self.index, 'nprobe') and hasattr(self.index, 'nlist')
        if is_ivf:
            max_nprobe = max(1, int(getattr(self.index, 'nlist', 1) or 1))
            current_nprobe = max(1, int(getattr(self.index, 'nprobe', 1) or 1))
            current_nprobe = min(current_nprobe, max_nprobe)
        else:
            max_nprobe = 1
            current_nprobe = 1

        results = []
        searched_count = 0
        search_attempts = 0

        while len(results) < k:
            # Set IVF nprobe (gradually expand covered inverted lists)
            if is_ivf and hasattr(self.index, 'nprobe'):
                try:
                    self.index.nprobe = int(current_nprobe)
                except Exception:
                    pass
            scores, indices = self.index.search(query_vector, min(current_search_k, self.index.ntotal))

            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue

                doc_id = self.index_to_id.get(idx)
                if doc_id and doc_id in self.metadatas:
                    metadata = self.metadatas[doc_id].copy()
                    text = metadata.pop('text', '')

                    if level_filter is not None:
                        doc_level = metadata.get('level')
                        if doc_level != level_filter:
                            continue

                    doc = Document(page_content=text, metadata=metadata)
                    results.append((doc, float(score)) if with_score else doc)

                    if len(results) >= k:
                        break

            searched_count = len(scores[0])
            search_attempts += 1

            # Prioritize expanding candidate count, then expand IVF nprobe; stop when limits reached
            expanded = False
            if len(results) < k and current_search_k < max_search_k:
                current_search_k = min(current_search_k * 2, max_search_k)
                expanded = True
                if level_filter is not None:
                    print(f"Level {level_filter} insufficient documents, attempt {search_attempts}, expanding candidates to {current_search_k}")
            if len(results) < k and is_ivf and current_nprobe < max_nprobe:
                current_nprobe = min(current_nprobe * 2, max_nprobe)
                expanded = True
                if level_filter is not None:
                    print(f"Level {level_filter} insufficient documents, attempt {search_attempts}, expanding nprobe to {current_nprobe}/{max_nprobe}")
            if len(results) < k and not expanded:
                # Reached full scan (k==ntotal and nprobe==nlist or non-IVF), stop if still insufficient
                if level_filter is not None:
                    print(f"Reached max search scope (k={max_search_k}, nprobe={current_nprobe}/{max_nprobe}), but only found {len(results)} level {level_filter} documents")
                break

        if level_filter is not None and searched_count > 0:
            print(f"Search stats: Requested {k} level {level_filter} documents, attempts {search_attempts}, actually searched {searched_count} documents, found {len(results)} results")

        return results

    def delete_document(self, doc_id: str):
        if doc_id in self.metadatas:
            del self.metadatas[doc_id]

        if doc_id in self.id_to_index:
            faiss_idx = self.id_to_index[doc_id]
            del self.id_to_index[doc_id]
            if faiss_idx in self.index_to_id:
                del self.index_to_id[faiss_idx]

        self._save_index(force=True)

    def update_document(self, doc_id: str, new_text: str, new_metadata: dict = None):
        self.delete_document(doc_id)
        self.add_documents([new_text], [new_metadata or {}])

    def get_stats(self) -> Dict[str, Any]:
        return {
            'total_documents': len(self.metadatas),
            'faiss_total': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'index_type': str(type(self.index)) if self.index else None,
            'pending_saves': getattr(self, 'pending_saves', 0),
            'total_saves': self.stats['total_saves'],
            'memory_usage_gb': self.stats['memory_usage'],
            'save_threshold': self.save_threshold,
            'gpu_available': False,
            'use_gpu': False,
            'ivf_is_trained': (self.index.is_trained if (self.index is not None and hasattr(self.index, "is_trained")) else None),
            'nlist': (self.index.nlist if (self.index is not None and hasattr(self.index, "nlist")) else None)
        }

    def force_save(self):
        """Force save index.
        - If IVF and not trained but has cached training data, complete training with existing samples and write index and metadata.
        - Then force write to disk.
        """
        try:
            if self.index is not None and self.index_type == "ivf":
                # Case: Untrained but has cache, complete training and append metadata
                need_train = hasattr(self.index, "is_trained") and not self.index.is_trained
                if need_train and self._train_buffer:
                    train_mat = np.vstack(self._train_buffer)
                    # Reduce nlist if samples insufficient
                    if hasattr(self.index, "nlist"):
                        nlist = self.index.nlist
                        if train_mat.shape[0] < nlist:
                            new_nlist = max(1, train_mat.shape[0])
                            print(f"Insufficient samples, rebuilding index during force_save: nlist {nlist} -> {new_nlist}")
                            quantizer = faiss.IndexFlatIP(self.dimension)
                            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, new_nlist, faiss.METRIC_INNER_PRODUCT)
                    print("force_save: Training IVF index...")
                    self.index.train(train_mat)
                    # Write cached batches
                    for (texts_b, metas_b, ids_b), embs_b in zip(self._train_meta_buffer, self._train_buffer):
                        self.index.add(embs_b)
                        for i, (doc_id, text, metadata) in enumerate(zip(ids_b, texts_b, metas_b)):
                            faiss_index = self.current_index + i
                            self.metadatas[doc_id] = {'text': text, **metadata}
                            self.id_to_index[doc_id] = faiss_index
                            self.index_to_id[faiss_index] = doc_id
                        self.current_index += len(ids_b)
                    # Clear cache
                    self._train_buffer.clear()
                    self._train_meta_buffer.clear()
            # Force write to disk
            self._save_index(force=True)
        except Exception as e:
            print(f"force_save 失败: {e}")

    def rebuild_index(self):
        if not self.metadatas:
            return

        print("Rebuilding FAISS index to clean up deleted documents...")

        valid_texts = []
        valid_metadatas = []
        valid_ids = []

        for doc_id, metadata in self.metadatas.items():
            if doc_id in self.id_to_index:
                valid_texts.append(metadata['text'])
                valid_metadatas.append({k: v for k, v in metadata.items() if k != 'text'})
                valid_ids.append(doc_id)

        # Clear existing index and mappings
        self.index = None
        self.id_to_index.clear()
        self.index_to_id.clear()
        self.current_index = 0
        self.pending_saves = 0

        # Reset IVF training status
        self._train_buffer.clear()
        self._train_meta_buffer.clear()
        self._trained = False

        # Re-add
        if valid_texts:
            self.add_documents(valid_texts, valid_metadatas)

        print(f"Index rebuild complete, remaining documents: {len(valid_texts)}")
