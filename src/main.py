import os
import argparse
from pdf_processor import PDFProcessor
from vector_db import VectorDatabase

def main():
    parser = argparse.ArgumentParser(description='Pharmaceutical Earnings Call Transcript Analyzer')
    parser.add_argument('--process-pdfs', action='store_true', help='Process PDF files and generate JSON')
    parser.add_argument('--create-vector-db', action='store_true', help='Create vector database from processed JSON')
    parser.add_argument('--company', type=str, help='Specific company to process (CIPLA or LUPIN). If not provided, processes all companies.')
    parser.add_argument('--processed-dir', type=str, default='processed', help='Directory for processed data files')
    parser.add_argument('--db-path', type=str, default='chroma_db', help='Path to store the ChromaDB database')
    parser.add_argument('--chunk-size', type=int, default=1000, help='Size of text chunks')
    parser.add_argument('--overlap', type=int, default=200, help='Overlap between chunks')
    
    args = parser.parse_args()
    
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Navigate to the project root directory
    root_dir = os.path.dirname(current_dir)
    
    # Set paths
    data_dir = os.path.join(root_dir, "data")
    processed_dir = os.path.join(root_dir, args.processed_dir)
    db_path = os.path.join(root_dir, args.db_path)
    
    if args.process_pdfs:
        print(f"Processing PDF files from {data_dir}...")
        processor = PDFProcessor(data_dir)
        processor.process_all_pdfs(
            output_dir=processed_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap
        )
    
    if args.create_vector_db:
        # Check if processed directory exists
        if not os.path.exists(processed_dir):
            print(f"Error: {processed_dir} not found. Run with --process-pdfs first.")
            return
        
        print(f"Creating vector database at {db_path}...")
        vector_db = VectorDatabase(processed_dir, db_path)
        vector_db.create_vector_store(args.company)

if __name__ == "__main__":
    main()
