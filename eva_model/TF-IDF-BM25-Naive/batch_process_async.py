"""
Batch processing script supporting concurrency
Uses asyncio for asynchronous question processing, significantly improving speed
"""


import json
import os
import asyncio
from typing import List, Dict, Any
from rag_comparison import TFIDFRAGSystem, BM25RAGSystem, FAISSRAGSystem


def load_questions(json_path: str) -> List[Dict[str, Any]]:
    """Load questions JSON file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    print(f"Loaded {len(questions)} questions")
    return questions


async def process_single_question(
    rag_system,
    question_item: Dict[str, Any],
    system_name: str,
    k: int = 3,
    semaphore: asyncio.Semaphore = None
) -> Dict[str, Any]:
    """Process a single question asynchronously"""
    question_id = question_item.get('id')
    question_type = question_item.get('type')
    question = question_item.get('question')
    
    # Use semaphore to control concurrency
    async with semaphore if semaphore else asyncio.Semaphore(10):
        try:
            print(f"[{system_name}] Start processing question ID: {question_id}")
            
            # Run synchronous RAG query in thread pool
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: rag_system.query(question, k=k)
            )
            
            # Build output format
            output_item = {
                "id": question_id,
                "type": question_type,
                "question": question,
                "contexts": result['retrieved_chunks'],
                "answer": result['answer']
            }
            
            print(f"[{system_name}] ✓ Completed question ID: {question_id} (Retrieved {len(result['retrieved_chunks'])} contexts)")
            return output_item
            
        except Exception as e:
            print(f"[{system_name}] ✗ Error ID: {question_id} - {str(e)}")
            return {
                "id": question_id,
                "type": question_type,
                "question": question,
                "contexts": [],
                "answer": f"Error: {str(e)}"
            }


async def process_questions_async(
    questions: List[Dict[str, Any]],
    rag_system,
    system_name: str,
    k: int = 3,
    max_concurrent: int = 10
) -> List[Dict[str, Any]]:
    """Process all questions asynchronously"""
    print(f"\n{'=' * 80}")
    print(f"Using {system_name} method to asynchronously process {len(questions)} questions")
    print(f"Max concurrency: {max_concurrent}")
    print(f"{'=' * 80}\n")
    
    # Create semaphore to control concurrency
    semaphore = asyncio.Semaphore(max_concurrent)
    
    # Create all tasks
    tasks = [
        process_single_question(rag_system, q, system_name, k, semaphore)
        for q in questions
    ]
    
    # Execute all tasks concurrently
    results = await asyncio.gather(*tasks)
    
    return results


def save_results(results: List[Dict[str, Any]], output_path: str):
    """Save results to JSON file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")


async def main_async():
    """Async main function"""
    import time
    
    # Configuration parameters
    knowledge_base_path = "/mnt/e/code/pythonProject/project/jifei/paper/MetaRAG/new/data/processed_data/sweat_metabolites_top3_only.txt"
    questions_path = "/mnt/e/code/pythonProject/project/jifei/paper/MetaRAG/old/eva_data/mix_data/merged_top20.json"
    k = 5  # Number of document chunks retrieved per question
    max_concurrent = 10  # Max concurrency, adjust according to API limits
    
    # OpenAI Configuration
    openai_api_key=""
    model_name="qwen-turbo"
    openai_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    print("=" * 80)
    print("Async Batch RAG QA Processing System")
    print("=" * 80)
    
    # Load questions
    print(f"\nLoading question file: {questions_path}")
    questions = load_questions(questions_path)
    
    # Initialize three RAG systems
    print("\n" + "=" * 80)
    print("Initializing RAG Systems...")
    print("=" * 80)
    
    print("\n1. Initializing TF-IDF RAG System")
    tfidf_system = TFIDFRAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        model_name=model_name
    )
    
    print("\n2. Initializing BM25 RAG System")
    bm25_system = BM25RAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        model_name=model_name
    )
    
    print("\n3. Initializing FAISS RAG System")
    faiss_system = FAISSRAGSystem(
        knowledge_base_path=knowledge_base_path,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        model_name=model_name
    )
    
    # Process questions and save results
    systems = {
        "TFIDF": (tfidf_system, "mix_120_tfidf_results.json"),
        "BM25": (bm25_system, "mix_120_bm25_results.json"),
        "FAISS": (faiss_system, "mix_120_faiss_results.json")
    }
    
    total_start_time = time.time()
    
    for system_name, (rag_system, output_file) in systems.items():
        start_time = time.time()
        
        results = await process_questions_async(
            questions=questions,
            rag_system=rag_system,
            system_name=system_name,
            k=k,
            max_concurrent=max_concurrent
        )
        
        save_results(results, output_file)
        
        elapsed_time = time.time() - start_time
        print(f"\n{system_name} method completed, time taken: {elapsed_time:.2f} seconds")
        print(f"Average per question: {elapsed_time/len(questions):.2f} seconds")
    
    total_elapsed_time = time.time() - total_start_time
    
    print("\n" + "=" * 80)
    print("All processing completed!")
    print("=" * 80)
    print(f"\nTotal time: {total_elapsed_time:.2f} seconds")
    print(f"Questions processed: {len(questions)} × 3 = {len(questions) * 3}")
    print(f"Average per question: {total_elapsed_time/(len(questions)*3):.2f} seconds")
    print("\nGenerated files:")
    print("  - mix_120_tfidf_results.json  (TF-IDF Results)")
    print("  - mix_120_bm25_results.json   (BM25 Results)")
    print("  - mix_120_faiss_results.json  (FAISS Results)")


def main():
    """Synchronous entry point"""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
