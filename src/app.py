import os
import json
import re
import streamlit as st
from vector_db import VectorDatabase
from datetime import datetime
from rag_pipeline import RAGPipeline
import time
import pandas as pd
from dotenv import load_dotenv
from pdf_extractor import PDFDataExtractor

# Load environment variables
load_dotenv()

# Configure the page
st.set_page_config(
    page_title="Pharma Earnings Call Analyzer",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize paths
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
processed_dir = os.path.join(root_dir, "processed")
db_path = os.path.join(root_dir, "chroma_db")

# Load index data to get available companies and dates
@st.cache_data
def load_index_data():
    index_path = os.path.join(processed_dir, "index.json")
    if os.path.exists(index_path):
        with open(index_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"companies": [], "total_documents": 0, "company_stats": {}}

# Load company summary data
@st.cache_data
def load_company_summary(company):
    summary_path = os.path.join(processed_dir, f"{company.lower()}_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

# Initialize vector database
@st.cache_resource
def get_vector_db():
    return VectorDatabase(processed_dir, db_path)

# Initialize RAG pipeline
@st.cache_resource
def get_rag_pipeline():
    return RAGPipeline()

# Initialize PDF extractor
@st.cache_resource
def get_pdf_extractor():
    return PDFDataExtractor()

# Custom function to format dates
def format_date(date_str):
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        return date_obj.strftime("%b %Y")
    except:
        return date_str

# Main application
def main():
    # Load data
    index_data = load_index_data()
    companies = index_data.get("companies", [])
    vector_db = get_vector_db()
    
    # Sidebar
    st.sidebar.title("💊 Pharma Earnings Call Analyzer")
    
    # Initialize RAG pipeline and PDF extractor
    rag_pipeline = get_rag_pipeline()
    pdf_extractor = get_pdf_extractor()
    
    # App mode selection
    app_mode = st.sidebar.radio("Select Mode", ["Search", "Conversation", "PDF Data Extractor"])
    st.sidebar.markdown("Explore pharmaceutical earnings call transcripts and get insights.")
    
    # Different sidebar options based on mode
    if app_mode == "Search":
        # Company selection
        company_option = st.sidebar.selectbox(
            "Select Company",
            ["All"] + companies,
            index=0
        )
        
        # Date range filters
        st.sidebar.subheader("Filters")
        
        # If a company is selected, load its summary data for filters
        available_dates = []
        available_quarters = []
        available_fiscal_years = []
        available_call_types = []
        
        if company_option != "All":
            company_summary = load_company_summary(company_option)
            available_dates = sorted(list(set([doc.get("report_date") for doc in company_summary])))
            available_quarters = sorted(list(set([doc.get("quarter") for doc in company_summary if doc.get("quarter") != "Unknown"])))
            available_fiscal_years = sorted(list(set([doc.get("fiscal_year") for doc in company_summary if doc.get("fiscal_year") != "Unknown"])))
            available_call_types = sorted(list(set([doc.get("call_type") for doc in company_summary if doc.get("call_type") != "Unknown"])))
        
        # Date filters
        if available_dates:
            date_filter = st.sidebar.multiselect(
                "Filter by Date",
                available_dates,
                default=[]
            )
        
        # Quarter filter
        if available_quarters:
            quarter_filter = st.sidebar.multiselect(
                "Filter by Quarter",
                available_quarters,
                default=[]
            )
        
        # Fiscal year filter
        if available_fiscal_years:
            fiscal_year_filter = st.sidebar.multiselect(
                "Filter by Fiscal Year",
                available_fiscal_years,
                default=[]
            )
        
        # Call type filter
        if available_call_types:
            call_type_filter = st.sidebar.multiselect(
                "Filter by Call Type",
                available_call_types,
                default=[]
            )
    
    elif app_mode == "Conversation":
        # For conversation mode, we only need company selection
        company_option = st.sidebar.selectbox(
            "Select Company",
            ["All"] + companies,
            index=0
        )
        
        # Add a button to clear conversation history
        if st.sidebar.button("Clear Conversation"):
            if "messages" in st.session_state:
                st.session_state.messages = []
            rag_pipeline.clear_memory()
    
    # Main content based on selected mode
    if app_mode == "Search":
        st.title("Pharmaceutical Earnings Call Search")
        
        # Display company stats
        if company_option == "All":
            st.subheader("Available Companies")
            cols = st.columns(len(companies))
            for i, company in enumerate(companies):
                with cols[i]:
                    st.metric(
                        label=company,
                        value=index_data["company_stats"].get(company, 0),
                        help=f"Number of earnings call transcripts for {company}"
                    )
        else:
            st.subheader(f"{company_option} Earnings Call Analysis")
            company_summary = load_company_summary(company_option)
            st.info(f"Found {len(company_summary)} earnings call transcripts for {company_option}")
            
            # Show some stats
            total_chunks = sum([doc.get("chunks_count", 0) for doc in company_summary])
            latest_call = max(available_dates) if available_dates else "N/A"
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Transcripts", len(company_summary))
            with col2:
                st.metric("Total Text Chunks", total_chunks)
            with col3:
                st.metric("Latest Call", format_date(latest_call))
        
        # Query section
        st.subheader("Ask a Question")
        query = st.text_input("Enter your question about earnings calls:", placeholder="e.g., What is Cipla's strategy for the US market?")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            n_results = st.number_input("Number of results", min_value=1, max_value=10, value=3)
        with col2:
            search_button = st.button("Search", type="primary", use_container_width=True)
        
        if search_button and query:
            with st.spinner("Searching and generating answer..."):
                # Enhance the query with specific context about earnings calls
                enhanced_query = f"In pharmaceutical earnings call transcripts: {query}"
                
                # Determine which companies to search
                search_company = company_option if company_option != "All" else None
                
                # Get RAG answer
                rag_result = rag_pipeline.query(query, company=search_company, n_results=n_results)
                
                # Display the AI answer
                st.markdown("### 🤖 AI Answer")
                st.markdown(rag_result["answer"])
                
                # Display source documents
                st.markdown("### Source Documents")
                if rag_result["sources"]:
                    for i, source_doc in enumerate(rag_result["sources"]):
                        metadata = source_doc.metadata
                        doc_text = source_doc.page_content
                        
                        # Display result in expander
                        with st.expander(f"Source {i+1} - {metadata.get('filename')} ({format_date(metadata.get('report_date', 'Unknown date'))})"):
                            st.markdown(f"**Source:** {metadata.get('filename')}")
                            st.markdown(f"**Date:** {format_date(metadata.get('report_date', 'Unknown date'))}")
                            if 'quarter' in metadata and 'fiscal_year' in metadata:
                                st.markdown(f"**Period:** {metadata.get('quarter')} {metadata.get('fiscal_year')}")
                            st.text_area("Content", doc_text, height=200)
                else:
                    st.info("No specific source documents were used for this answer.")
                
                # Traditional search results
                st.markdown("### Traditional Search Results")
                # Determine which companies to search
                search_companies = [company_option] if company_option != "All" else companies
                
                all_results = {}
                for company in search_companies:
                    results = vector_db.query_collection(company, enhanced_query, n_results=n_results*2)  # Retrieve more results initially
                    if results:
                        # Filter results with better relevance scores
                        # Lower distance means higher relevance
                        filtered_results = {
                            "ids": [results["ids"][0][i] for i in range(len(results["ids"][0])) if results["distances"][0][i] < 0.6],
                            "documents": [results["documents"][0][i] for i in range(len(results["documents"][0])) if results["distances"][0][i] < 0.6],
                            "metadatas": [results["metadatas"][0][i] for i in range(len(results["metadatas"][0])) if results["distances"][0][i] < 0.6],
                            "distances": [results["distances"][0][i] for i in range(len(results["distances"][0])) if results["distances"][0][i] < 0.6]
                        }
                        
                        # Limit to requested number of results
                        for key in filtered_results:
                            filtered_results[key] = filtered_results[key][:n_results]
                        
                        if filtered_results["documents"]:
                            all_results[company] = filtered_results
                
                if not all_results:
                    st.error("No relevant results found. Please try a different query.")
                else:
                    # Display results by company
                    for company, results in all_results.items():
                        st.markdown(f"#### Results from {company}")
                        
                        # For each result
                        for i in range(len(results["documents"])):
                            doc = results["documents"][i]
                            metadata = results["metadatas"][i]
                            distance = results["distances"][i]
                            
                            # Display result in expander
                            with st.expander(f"Match {i+1} - {format_date(metadata['report_date'])} (Relevance: {(1-distance)*100:.1f}%)"):
                                st.markdown(f"**Source:** {metadata['filename']}")
                                st.markdown(f"**Date:** {format_date(metadata['report_date'])}")
                                st.text_area("Content", doc, height=200)
    
    elif app_mode == "Conversation":
        st.title("Pharmaceutical Earnings Call Conversation")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
            # Add a welcome message
            if company_option == "All":
                welcome_msg = "Hello! I'm your pharmaceutical earnings call assistant. I can answer questions about CIPLA and LUPIN earnings calls. What would you like to know?"
            else:
                welcome_msg = f"Hello! I'm your pharmaceutical earnings call assistant. I can answer questions about {company_option} earnings calls. What would you like to know?"
            
            st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("What would you like to know about the earnings calls?"):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                with st.spinner("Thinking..."):
                    # Determine which company to query
                    chat_company = company_option if company_option != "All" else companies[0]  # Default to first company if "All" is selected
                    
                    # Generate response
                    response = rag_pipeline.chat(prompt, chat_company)
                    
                    # Add response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response["answer"]})
                    
                    # Display response
                    message_placeholder.markdown(response["answer"])
                    
        # Export conversation functionality
        if st.session_state.messages and len(st.session_state.messages) > 1:  # Only show if there's actual conversation
            st.markdown("---")
            
            if st.button("Export Conversation"):
                # Create text content for export
                export_text = f"# Pharmaceutical Earnings Call Conversation\n\n"
                export_text += f"Company Context: {company_option}\n"
                export_text += f"Exported on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                export_text += "## Conversation\n\n"
                
                for msg in st.session_state.messages:
                    role_label = "AI Assistant" if msg["role"] == "assistant" else "User"
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    export_text += f"**{role_label}** ({timestamp}):\n{msg['content']}\n\n"
                
                # Create download button for the text file
                st.download_button(
                    label="Download Conversation as Text",
                    data=export_text,
                    file_name=f"conversation_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
    
    # PDF Data Extractor mode
    elif app_mode == "PDF Data Extractor":
        st.title("PDF Data Extractor")
        st.markdown("""
        Upload a financial PDF to extract tables, Nifty/Sensex data, and other financial metrics.
        This tool is especially useful for MoneyControl PDFs and other financial reports.
        """)
        
        # File upload
        uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
        
        if uploaded_file is not None:
            # Options for extraction
            st.subheader("Extraction Options")
            extraction_type = st.radio(
                "Select data to extract:",
                ["All Tables", "Nifty/Sensex Data", "Financial Metrics", "Full Extraction"]
            )
            
            # Page selection
            page_option = st.radio("Pages to analyze:", ["All Pages", "Specific Pages"])
            pages = "all"
            if page_option == "Specific Pages":
                pages = st.text_input("Enter page numbers (comma-separated, e.g., 1,3,5):", "1")
            
            # Process button
            if st.button("Process PDF", type="primary"):
                with st.spinner("Extracting data from PDF..."):
                    try:
                        if extraction_type == "All Tables":
                            tables = pdf_extractor.extract_tables(uploaded_file, pages=pages)
                            if tables:
                                st.success(f"Found {len(tables)} tables in the document")
                                for i, table in enumerate(tables):
                                    st.subheader(f"Table {i+1}")
                                    st.dataframe(table)
                                    
                                    # Add download button for each table
                                    csv = table.to_csv(index=False).encode('utf-8')
                                    st.download_button(
                                        label=f"Download Table {i+1} as CSV",
                                        data=csv,
                                        file_name=f'table_{i+1}.csv',
                                        mime='text/csv',
                                    )
                            else:
                                st.warning("No tables found in the document")
                                
                        elif extraction_type == "Nifty/Sensex Data":
                            nifty_sensex_data = pdf_extractor.extract_nifty_sensex_data(uploaded_file, pages=pages)
                            if nifty_sensex_data:
                                st.success(f"Found {len(nifty_sensex_data)} Nifty/Sensex related tables")
                                for name, table in nifty_sensex_data.items():
                                    st.subheader(name.replace('_', ' ').title())
                                    st.dataframe(table)
                                    
                                    # Add download button for each table
                                    csv = table.to_csv(index=False).encode('utf-8')
                                    st.download_button(
                                        label=f"Download {name.replace('_', ' ').title()} as CSV",
                                        data=csv,
                                        file_name=f'{name}.csv',
                                        mime='text/csv',
                                    )
                            else:
                                st.warning("No Nifty/Sensex data found in the document")
                                
                        elif extraction_type == "Financial Metrics":
                            metrics = pdf_extractor.extract_financial_metrics(uploaded_file, pages=pages)
                            if metrics:
                                st.success(f"Found {len(metrics)} financial metrics")
                                # Convert to DataFrame for better display
                                metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
                                st.dataframe(metrics_df)
                                
                                # Add download button
                                csv = metrics_df.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="Download Metrics as CSV",
                                    data=csv,
                                    file_name='financial_metrics.csv',
                                    mime='text/csv',
                                )
                            else:
                                st.warning("No financial metrics found in the document")
                                
                        elif extraction_type == "Full Extraction":
                            all_data = pdf_extractor.extract_all_data(uploaded_file, pages=pages)
                            
                            # Show metadata
                            st.subheader("Document Metadata")
                            metadata_df = pd.DataFrame(list(all_data['metadata'].items()), columns=['Property', 'Value'])
                            st.dataframe(metadata_df)
                            
                            # Show tables
                            if all_data['tables']:
                                st.subheader("Tables")
                                table_tabs = st.tabs([f"Table {i+1}" for i in range(len(all_data['tables']))])
                                for i, tab in enumerate(table_tabs):
                                    with tab:
                                        st.dataframe(all_data['tables'][i])
                                        csv = all_data['tables'][i].to_csv(index=False).encode('utf-8')
                                        st.download_button(
                                            label="Download as CSV",
                                            data=csv,
                                            file_name=f'table_{i+1}.csv',
                                            mime='text/csv',
                                        )
                            
                            # Show Nifty/Sensex data
                            if all_data['nifty_sensex_data']:
                                st.subheader("Nifty/Sensex Data")
                                for name, table in all_data['nifty_sensex_data'].items():
                                    st.markdown(f"**{name.replace('_', ' ').title()}**")
                                    st.dataframe(table)
                            
                            # Show financial metrics
                            if all_data['financial_metrics']:
                                st.subheader("Financial Metrics")
                                metrics_df = pd.DataFrame(list(all_data['financial_metrics'].items()), 
                                                          columns=['Metric', 'Value'])
                                st.dataframe(metrics_df)
                            
                            # Show text preview
                            if all_data['text']:
                                with st.expander("Document Text Preview"):
                                    st.text(all_data['text'][:2000] + "..." if len(all_data['text']) > 2000 else all_data['text'])
                    
                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")
    
    # Information section at the bottom
    with st.expander("About this app"):
        st.markdown("""
        This app analyzes pharmaceutical earnings call transcripts using vector embeddings and semantic search.
        
        - Browse transcripts by company, date, quarter, and call type
        - Ask questions about company strategy, performance, and management focus
        - View relevant excerpts from earnings call transcripts
        - Extract data from financial PDFs, including Nifty and Sensex data
        
        The database currently contains earnings call transcripts for CIPLA and LUPIN.
        """)

if __name__ == "__main__":
    main()
