"""
Main entry point for the RAG Question Answering System.
"""

import argparse
import json
from service.rag_service import RAGService


def main():
    """
    Main function to parse arguments and run the RAG system.
    """
    parser = argparse.ArgumentParser(description="Metabolite RAG Question Answering System")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild knowledge base")
    parser.add_argument("--query", type=str, help="Query question")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--test", action="store_true", help="Run test queries")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")
    parser.add_argument("--batch-size", type=int, default=2048, help="Batch processing size (default: 2048)")
    parser.add_argument("--vector-store", type=str, default="chroma", choices=["chroma"], help="Vector store type (default: chroma)")
    
    args = parser.parse_args()
    
    # Initialize RAG service
    rag_service = RAGService(vector_store_type=args.vector_store)
    
    try:
        # Initialize service
        print("Initializing RAG Question Answering System...")
        rag_service.initialize(rebuild_knowledge_base=args.rebuild, batch_size=args.batch_size)
        
        if args.stats:
            # Show statistics
            stats = rag_service.get_statistics()
            print("\n=== System Statistics ===")
            print(json.dumps(stats, indent=2, ensure_ascii=False))
            return
        
        
        if args.query:
            # Single query
            print(f"\n=== Query: {args.query} ===")
            result = rag_service.query(args.query)
            
            if result['success']:
                print(f"\nAnswer:\n{result['answer']}")
                print(f"\nRetrieval Information:")
                print(f"- Extracted Entities: {result['entities']}")
                print(f"- Hierarchical Structures: {result['hierarchical_structure_count']}")
            else:
                print(f"Query Failed: {result.get('error', 'Unknown Error')}")
            return
        
        if args.interactive:
            # Interactive mode
            print("\n=== Interactive QA Mode ===")
            print("Enter your question (type 'quit' or 'exit' to exit):")
            
            while True:
                try:
                    user_input = input("\nQuestion: ").strip()
                    
                    if user_input.lower() in ['quit', 'exit']:
                        print("Thank you for using the RAG Question Answering System!")
                        break
                    
                    if not user_input:
                        continue
                    
                    # Process query
                    result = rag_service.query(user_input)
                    if result['success']:
                        print(f"\nAnswer:\n{result['answer']}")
                    else:
                        print(f"Query Failed: {result.get('error')}")
        
                    
                except KeyboardInterrupt:
                    print("\n\nThank you for using the RAG Question Answering System!")
                    break
                except Exception as e:
                    print(f"\nError processing query: {e}")
            return
        
        # Default help message
        print("\n=== RAG Question Answering System Ready ===")
        print("Usage:")
        print("  --query 'question' : Single query")
        print("  --interactive      : Interactive QA mode")
        print("  --test             : Run test queries")
        print("  --rebuild          : Rebuild knowledge base")
        print("  --stats            : Show system statistics")
        print("  --vector-store     : Select vector store type (chroma)")
        print("  --batch-size       : Set batch size")
        print("\nExample:")
        print("  python rag_qa_system.py --query 'What is 1-Methylhistidine?'")
        print("  python rag_qa_system.py --interactive --vector-store chroma")
        print("  python rag_qa_system.py --rebuild --batch-size 500 --vector-store chroma")
        
    except Exception as e:
        print(f"System initialization failed: {e}")
        import traceback
        traceback.print_exc()





if __name__ == "__main__":
    main() 