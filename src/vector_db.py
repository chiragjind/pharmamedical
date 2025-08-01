import os
import json
import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm

class VectorDatabase:
    def __init__(self, processed_dir="processed", db_path="chroma_db"):
        """
        Initialize the vector database with processed data.
        
        Args:
            processed_dir (str): Path to the directory containing processed JSON data.
            db_path (str): Path to store the ChromaDB database.
        """
        self.processed_dir = processed_dir
        self.db_path = db_path
        self.embedding_function = embedding_functions.DefaultEmbeddingFunction()
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=db_path)
        
    def load_processed_data(self, company=None):
        """
        Load processed data from JSON files.
        
        Args:
            company (str, optional): Company name to load data for. If None, loads all companies.
            
        Returns:
            dict: Dictionary mapping company names to lists of documents.
        """
        result = {}
        
        # Load index file to get list of companies
        index_path = os.path.join(self.processed_dir, "index.json")
        if os.path.exists(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
                companies = index_data.get("companies", [])
        else:
            # If index file doesn't exist, look for JSON files in the directory
            companies = []
            for filename in os.listdir(self.processed_dir):
                if filename.endswith("_processed_data.json"):
                    company_name = filename.split("_")[0].upper()
                    companies.append(company_name)
        
        # If a specific company is requested, only load that one
        if company is not None:
            companies = [company] if company in companies else []
            
        # Load data for each company
        for company_name in companies:
            json_path = os.path.join(self.processed_dir, f"{company_name.lower()}_processed_data.json")
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    result[company_name] = json.load(f)
                    
        return result
    
    def create_vector_store(self, company=None):
        """
        Create vector store from processed data.
        
        Args:
            company (str, optional): Specific company to process. If None, processes all companies.
        """
        # Load data
        data_by_company = self.load_processed_data(company)
        
        if not data_by_company:
            print("No processed data found. Please run pdf_processor.py first.")
            return
            
        # Process each company
        for company_name, documents in data_by_company.items():
            print(f"Creating collection for {company_name}...")
            
            # Create collection if it doesn't exist
            try:
                collection = self.client.get_collection(name=company_name)
                print(f"Collection {company_name} already exists. Recreating...")
                self.client.delete_collection(name=company_name)
            except:
                pass
                
            collection = self.client.create_collection(
                name=company_name,
                embedding_function=self.embedding_function
            )
            
            # Add documents to collection
            for doc in tqdm(documents):
                chunks = doc.get("chunks", [])
                
                # Skip if no chunks
                if not chunks:
                    continue
                
                # Prepare data for batch add
                ids = []
                texts = []
                metadatas = []
                
                for chunk in chunks:
                    ids.append(chunk["chunk_id"])
                    texts.append(chunk["text"])
                    metadatas.append({
                        "company": company_name,
                        "report_date": doc["report_date"],
                        "filename": doc["filename"],
                        "chunk_index": chunk["metadata"]["chunk_index"]
                    })
                
                # Add chunks in batches to avoid memory issues
                batch_size = 100
                for i in range(0, len(ids), batch_size):
                    batch_ids = ids[i:i+batch_size]
                    batch_texts = texts[i:i+batch_size]
                    batch_metadatas = metadatas[i:i+batch_size]
                    
                    collection.add(
                        ids=batch_ids,
                        documents=batch_texts,
                        metadatas=batch_metadatas
                    )
            
            print(f"Added {collection.count()} chunks to {company_name} collection")
        
        print("Vector store creation completed!")
    
    def query_collection(self, company, query_text, n_results=5):
        """
        Query a specific company collection.
        
        Args:
            company (str): Company name/collection.
            query_text (str): Query text.
            n_results (int): Number of results to return.
            
        Returns:
            dict: Query results.
        """
        try:
            collection = self.client.get_collection(name=company)
            results = collection.query(
                query_texts=[query_text],
                n_results=n_results
            )
            return results
        except Exception as e:
            print(f"Error querying collection {company}: {e}")
            return None
    
    def query_all(self, query_text, n_results=5):
        """
        Query all collections.
        
        Args:
            query_text (str): Query text.
            n_results (int): Number of results per collection.
            
        Returns:
            dict: Results by company.
        """
        results = {}
        collections = self.client.list_collections()
        
        for collection_info in collections:
            company = collection_info.name
            collection_results = self.query_collection(company, query_text, n_results)
            if collection_results:
                results[company] = collection_results
        
        return results

if __name__ == "__main__":
    # Test vector database creation
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    processed_dir = os.path.join(root_dir, "processed")
    db_path = os.path.join(root_dir, "chroma_db")
    
    # Check if processed directory exists
    if not os.path.exists(processed_dir):
        print(f"Error: {processed_dir} not found. Run pdf_processor.py first.")
        exit(1)
    
    vector_db = VectorDatabase(processed_dir, db_path)
    vector_db.create_vector_store()
    
    # Test query
    print("\nTesting query...")
    results = vector_db.query_all("What is the company's outlook on market growth?", n_results=3)
    for company, res in results.items():
        print(f"\nResults for {company}:")
        for i, (doc, dist) in enumerate(zip(res["documents"][0], res["distances"][0])):
            print(f"Match {i+1} (Distance: {dist:.4f}):")
            print(doc[:200] + "..." if len(doc) > 200 else doc)
            print("-" * 50)
