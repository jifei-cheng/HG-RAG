"""
Main execution script for building the metabolite multi-layer tree structure.
"""

import os
import sys
import time
from service import MetaboliteTreeService
from config import Config

def main():
    """
    Main function to execute the tree building process.
    """
    print("=== Metabolite Multi-layer Tree Builder ===")
    
    # Input and output path configuration
    input_file = Config.get("ORI_DATA_PATH")
    output_dir = Config.get("MS_TREE_PATH")
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist")
        return False
    
    # Get file size information
    file_size = os.path.getsize(input_file) / (1024 * 1024)  # MB
    print(f"Input file: {input_file}")
    print(f"File size: {file_size:.1f} MB")
    print(f"Output directory: {output_dir}")
    
    # Create service instance
    print("\nInitializing tree service...")
    tree_service = MetaboliteTreeService()
    
    # Start building tree structure
    print("\nStarting to build tree structure...")
    start_time = time.time()
    
    try:
        # Build tree structure
        success = tree_service.build_tree_from_json(input_file)
        
        if not success:
            print("Failed to build tree structure!")
            return False
        
        # Save results to files
        print("\nSaving results...")
        tree_service.save_to_files(output_dir)
        
        # Calculate duration
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n=== Build Complete ===")
        print(f"Total time: {duration:.2f} seconds")
        print(f"Results saved to directory: {os.path.abspath(output_dir)}")
        
        # Output generated file list
        print(f"\nGenerated files:")
        output_files = [
            "raw_data.json",
            "tree_structure.json", 
            "synonyms_mapping.json"
        ]
        
        for filename in output_files:
            filepath = os.path.join(output_dir, filename)
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath) / (1024 * 1024)
                print(f"  - {filename} ({file_size:.1f} MB)")
        
        return True
        
    except KeyboardInterrupt:
        print("\n\nUser interrupted operation")
        return False
    except Exception as e:
        print(f"\nException occurred during build: {e}")
        import traceback
        traceback.print_exc()
        return False



if __name__ == "__main__":
   
    # Run full build
    success = main()
    sys.exit(0 if success else 1) 