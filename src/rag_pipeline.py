import os
import json
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain.chains import RetrievalQA, LLMChain, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()

class RAGPipeline:
    def __init__(self):
        """
        Initialize the RAG pipeline with OpenAI models.
        """
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model_name = os.getenv("MODEL_NAME", "gpt-3.5-turbo-1106")
        self.chroma_db_path = os.getenv("CHROMA_DB_PATH", "chroma_db")
        self.processed_data_path = os.getenv("PROCESSED_DATA_PATH", "processed")
        
        # Check if API key is set
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY in .env file.")
        
        # Initialize embedding model
        self.embeddings = OpenAIEmbeddings(openai_api_key=self.api_key)
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model_name=self.model_name,
            temperature=0.2,
            openai_api_key=self.api_key
        )
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Load available companies
        self.companies = self._load_companies()
        
    def _load_companies(self) -> List[str]:
        """
        Load list of available companies from index.json.
        """
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Navigate to the project root directory
        root_dir = os.path.dirname(current_dir)
        
        index_path = os.path.join(root_dir, self.processed_data_path, "index.json")
        if os.path.exists(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
                return index_data.get("companies", [])
        return []
    
    def _create_qa_chain(self, company: str) -> RetrievalQA:
        """
        Create QA chain for a specific company.
        
        Args:
            company (str): Company name.
            
        Returns:
            RetrievalQA: QA chain for the company.
        """
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Navigate to the project root directory
        root_dir = os.path.dirname(current_dir)
        db_path = os.path.join(root_dir, self.chroma_db_path)
        
        # Create Chroma db instance
        db = Chroma(
            collection_name=company,
            embedding_function=self.embeddings,
            persist_directory=db_path
        )
        
        # Create QA chain
        template = """You are an expert analyst of pharmaceutical earnings call transcripts.
        Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Use three sentences maximum and keep the answer concise.
        
        {context}
        
        Question: {question}
        Answer:"""
        
        qa_prompt = PromptTemplate.from_template(template)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=db.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": qa_prompt},
            return_source_documents=True
        )
        
        return qa_chain
    
    def query(self, question: str, company: str = None, n_results: int = 3) -> Dict[str, Any]:
        """
        Query the RAG pipeline.
        
        Args:
            question (str): Question to ask.
            company (str, optional): Company to query. If None, queries all companies.
            n_results (int, optional): Number of results to return.
            
        Returns:
            Dict[str, Any]: Results with answer and sources.
        """
        if not question:
            return {"answer": "Please provide a question.", "sources": []}
        
        # Determine which companies to query
        companies_to_query = [company] if company and company in self.companies else self.companies
        
        all_sources = []
        all_answers = []
        
        for company_name in companies_to_query:
            try:
                # Create QA chain for company
                qa_chain = self._create_qa_chain(company_name)
                
                # Query
                result = qa_chain({"query": question})
                
                # Add company name to sources
                sources = result.get("source_documents", [])
                for source in sources:
                    if hasattr(source, "metadata"):
                        source.metadata["company"] = company_name
                
                all_sources.extend(sources[:n_results])
                all_answers.append(f"[{company_name}] {result['result']}")
            except Exception as e:
                all_answers.append(f"[{company_name}] Error: {str(e)}")
        
        # Combine answers
        if len(all_answers) == 1:
            final_answer = all_answers[0]
        else:
            final_answer = "\n\n".join(all_answers)
        
        return {
            "answer": final_answer,
            "sources": all_sources
        }
    
    def query_with_filter(self, 
                         question: str, 
                         company: str = None, 
                         date_filter: List[str] = None,
                         quarter_filter: List[str] = None,
                         fiscal_year_filter: List[str] = None,
                         call_type_filter: List[str] = None,
                         n_results: int = 3) -> Dict[str, Any]:
        """
        Query the RAG pipeline with filters.
        
        Args:
            question (str): Question to ask.
            company (str, optional): Company to query. If None, queries all companies.
            date_filter (List[str], optional): List of dates to filter by.
            quarter_filter (List[str], optional): List of quarters to filter by.
            fiscal_year_filter (List[str], optional): List of fiscal years to filter by.
            call_type_filter (List[str], optional): List of call types to filter by.
            n_results (int, optional): Number of results to return.
            
        Returns:
            Dict[str, Any]: Results with answer and sources.
        """
        # This is a placeholder for future implementation
        # Current version of ChromaDB with langchain integration has limitations
        # for complex filtering, so we'll implement this in the future
        return self.query(question, company, n_results)


    def create_conversation_chain(self, company: str) -> ConversationalRetrievalChain:
        """
        Create a conversational chain for chat mode.
        
        Args:
            company (str): Company name to query.
            
        Returns:
            ConversationalRetrievalChain: Chain for conversation.
        """
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Navigate to the project root directory
        root_dir = os.path.dirname(current_dir)
        db_path = os.path.join(root_dir, self.chroma_db_path)
        
        # Create Chroma db instance
        db = Chroma(
            collection_name=company,
            embedding_function=self.embeddings,
            persist_directory=db_path
        )
        
        # Create a conversational chain
        condense_template = """
        Given the following conversation and a follow up question, rephrase the follow up question 
        to be a standalone question that captures all relevant context from the conversation.
        
        Chat History:
        {chat_history}
        
        Follow Up Input: {question}
        Standalone question:
        """
        condense_prompt = PromptTemplate.from_template(condense_template)
        
        qa_template = """
        You are PharmAnalyst, an expert in pharmaceutical industry earnings calls analysis.
        Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Provide detailed responses with specific data points from the transcripts when available.
        
        Context from {company} earnings calls:
        {context}
        
        Question: {question}
        
        Answer:
        """
        
        qa_prompt = PromptTemplate.from_template(qa_template).partial(company=company)
        
        conversation_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=db.as_retriever(search_kwargs={"k": 5}),
            memory=self.memory,
            condense_question_prompt=condense_prompt,
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            return_source_documents=True
        )
        
        return conversation_chain
    
    def chat(self, question: str, company: str) -> Dict[str, Any]:
        """
        Have a conversation with the RAG system.
        
        Args:
            question (str): The user's question
            company (str): Company to query
            
        Returns:
            Dict[str, Any]: Results with answer and sources
        """
        if not question:
            return {"answer": "Please provide a question.", "sources": []}
        
        if company not in self.companies:
            return {"answer": f"Company {company} not found in database.", "sources": []}
        
        try:
            # Create conversation chain
            conversation_chain = self.create_conversation_chain(company)
            
            # Query the chain
            result = conversation_chain({"question": question})
            
            return {
                "answer": result["answer"],
                "sources": result.get("source_documents", [])
            }
        except Exception as e:
            return {"answer": f"Error: {str(e)}", "sources": []}
    
    def clear_memory(self):
        """Clear the conversation memory."""
        self.memory.clear()


# Example usage
if __name__ == "__main__":
    rag_pipeline = RAGPipeline()
    result = rag_pipeline.query("What is Cipla's strategy for the US market?", company="CIPLA")
    print(result["answer"])
    print("\nSources:")
    for i, source in enumerate(result["sources"]):
        print(f"{i+1}. {source.metadata.get('filename')} - {source.metadata.get('report_date')}")
