import os
import json
import re
from datetime import datetime
from pypdf import PdfReader
from tqdm import tqdm

class PDFProcessor:
    def __init__(self, data_dir):
        """
        Initialize the PDF processor with the directory containing PDF files.
        
        Args:
            data_dir (str): Path to the directory containing PDF files.
        """
        self.data_dir = data_dir
        self.companies = self._get_companies()
        
    def _get_companies(self):
        """Get list of company folders in the data directory."""
        return [folder for folder in os.listdir(self.data_dir) 
                if os.path.isdir(os.path.join(self.data_dir, folder))]
    
    def extract_date_from_filename(self, filename):
        """
        Extract the date from the transcript filename.
        
        Args:
            filename (str): Transcript filename.
            
        Returns:
            datetime: Date object representing the report date.
        """
        # Extract month and year from filename
        pattern = r'_(\w+)_(\d{4})\.pdf$'
        match = re.search(pattern, filename)
        
        if match:
            month_name, year = match.groups()
            # Convert month name to number
            month_map = {
                'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
            }
            month = month_map.get(month_name, 1)  # Default to January if not found
            
            # Create date object (use 1 as the day)
            return datetime(int(year), month, 1).strftime('%Y-%m-%d')
        
        return None
    
    def extract_text_from_pdf(self, pdf_path):
        """
        Extract text content from a PDF file.
        
        Args:
            pdf_path (str): Path to the PDF file.
            
        Returns:
            str: Extracted text content.
        """
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def extract_management_team(self, text):
        """
        Extract management team information from the transcript.
        This is a simple heuristic-based approach and might need refinement.
        
        Args:
            text (str): The transcript text.
            
        Returns:
            list: List of identified management personnel.
        """
        # Extract the first few pages where management info is typically found
        first_part = text[:5000] if len(text) > 5000 else text
        
        # Look for the MANAGEMENT: section which appears in the Cipla transcripts
        management_team = []
        
        # Pattern to match lines like "MR. UMANG VOHRA – MD & GLOBAL CEO, CIPLA LIMITED"
        management_pattern = r"(?:MR\.|DR\.|MS\.|MRS\.)?\s*([A-Z][A-Za-z.\s]+ [A-Z][A-Za-z.\s]+)\s*[-–—]\s*([^,\n]+)"
        matches = re.findall(management_pattern, first_part)
        
        for match in matches:
            name = match[0].strip()
            role = match[1].strip()
            management_team.append(f"{name} - {role}")
        
        # If no matches found with the above pattern, try a more general approach
        if not management_team:
            # Look for sections typically containing management info
            management_section_patterns = [
                r"MANAGEMENT:(.+?)(?:MODERATOR|Analyst|Conference Call|\n\n)",
                r"Management Participants:(.+?)(?:Analyst|Conference Call|\n\n)",
                r"Corporate Participants:(.+?)(?:Analyst|Conference Call|\n\n)"
            ]
            
            for pattern in management_section_patterns:
                match = re.search(pattern, first_part, re.DOTALL | re.IGNORECASE)
                if match:
                    section = match.group(1)
                    # Extract names and roles
                    persons = re.findall(r"([A-Z][a-z]+ [A-Z][a-z]+)[^\n]*?(?:CEO|CFO|Director|Officer|President|Chairman|Head)", section)
                    management_team.extend(persons)
        
        return list(set(management_team))  # Remove duplicates
    
    def extract_analyst_questions(self, text):
        """
        Extract main questions from analysts in the Q&A section.
        
        Args:
            text (str): The transcript text.
            
        Returns:
            list: List of extracted questions.
        """
        # Look for Q&A section markers
        qa_section_markers = [
            r"Question and Answer Session",
            r"Question-and-Answer Session",
            r"Q&A Session",
            r"Questions and Answers"
        ]
        
        qa_section = ""
        for marker in qa_section_markers:
            match = re.search(f"{marker}(.+)", text, re.DOTALL | re.IGNORECASE)
            if match:
                qa_section = match.group(1)
                break
        
        # If no explicit Q&A section found, look for the part after the financial details
        if not qa_section:
            # Often the Q&A starts after phrases like "I would now like to open the floor for questions"
            qa_start_markers = [
                r"open the floor for questions",
                r"open the call for questions",
                r"begin the question and answer session",
                r"open the line for questions"
            ]
            
            for marker in qa_start_markers:
                match = re.search(f"{marker}(.+)", text, re.DOTALL | re.IGNORECASE)
                if match:
                    qa_section = match.group(1)
                    break
        
        if not qa_section:
            return []
            
        # Extract questions with analyst names
        # Format is often like "Analyst Name (Company): Question text?"
        question_patterns = [
            r"([A-Z][a-z]+ [A-Z][a-z]+)(?:\s*\([^)]+\))?:\s*([^?]+\?)",  # Name (Company): Question?
            r"(?:Q:|Question:)\s*([^?]+\?)",  # Q: Question?
            r"(?<!\w)Q(?:\d+)?:\s*([^?]+\?)"  # Q1: Question?
        ]
        
        all_questions = []
        
        for pattern in question_patterns:
            matches = re.findall(pattern, qa_section, re.MULTILINE)
            
            if isinstance(matches, list) and matches:
                if isinstance(matches[0], tuple):
                    # For pattern with analyst name
                    for match in matches:
                        if len(match) == 2:
                            analyst, question = match
                            all_questions.append({
                                "analyst": analyst.strip(),
                                "question": question.strip()
                            })
                        else:
                            all_questions.append(match.strip())
                else:
                    # For simpler patterns
                    all_questions.extend([q.strip() for q in matches])
        
        # If structured extraction failed, fall back to a simpler approach
        if not all_questions:
            # Look for sentence ending with question mark
            simple_questions = re.findall(r"([A-Z][^.!?]*\?)", qa_section)
            all_questions = [q.strip() for q in simple_questions if len(q.strip()) > 15]
        
        # If the questions are dictionaries, return them as is
        if all_questions and isinstance(all_questions[0], dict):
            return all_questions
        
        # Otherwise return a cleaned list of question strings
        return [q for q in all_questions if len(q) > 15]
    
    def _extract_quarter_from_text(self, text):
        """
        Extract the quarter information from the transcript text.
        
        Args:
            text (str): The transcript text.
            
        Returns:
            str: Quarter information (e.g., 'Q1', 'Q2', etc.) or None if not found.
        """
        # Look for quarter information in the first 1000 characters
        first_part = text[:1000]
        quarter_match = re.search(r'Q(\d)\s+(?:FY|CY|F?20)\d{2}', first_part)
        if quarter_match:
            return f"Q{quarter_match.group(1)}"
        return None
    
    def _extract_quarter_from_filename(self, filename):
        """
        Infer quarter from month in filename.
        
        Args:
            filename (str): The filename.
            
        Returns:
            str: Inferred quarter or None.
        """
        month_match = re.search(r'_(\w{3})_\d{4}', filename)
        if month_match:
            month = month_match.group(1)
            # Map months to quarters (assuming fiscal year starts in April)
            quarter_map = {
                'Apr': 'Q1', 'May': 'Q1', 'Jun': 'Q1',
                'Jul': 'Q2', 'Aug': 'Q2', 'Sep': 'Q2',
                'Oct': 'Q3', 'Nov': 'Q3', 'Dec': 'Q3',
                'Jan': 'Q4', 'Feb': 'Q4', 'Mar': 'Q4'
            }
            return quarter_map.get(month)
        return None
    
    def _extract_fiscal_year_from_text(self, text):
        """
        Extract the fiscal year from the transcript text.
        
        Args:
            text (str): The transcript text.
            
        Returns:
            str: Fiscal year (e.g., 'FY19') or None if not found.
        """
        # Look for fiscal year in the first 1000 characters
        first_part = text[:1000]
        # Pattern for "FY19", "FY 19", "FY2019", "Fiscal Year 2019", etc.
        fy_match = re.search(r'(?:FY|Fiscal Year)\s*(?:20)?(\d{2})', first_part)
        if fy_match:
            return f"FY{fy_match.group(1)}"
        return None
    
    def _extract_fiscal_year_from_filename(self, filename):
        """
        Extract fiscal year based on the date in the filename.
        
        Args:
            filename (str): The filename.
            
        Returns:
            str: Fiscal year or None.
        """
        year_match = re.search(r'_(\d{4})\.pdf$', filename)
        if year_match:
            calendar_year = int(year_match.group(1))
            # Assuming fiscal year is calendar year - 1 for quarters in Jan-Mar
            # and calendar year for quarters in Apr-Dec
            month_match = re.search(r'_(\w{3})_\d{4}', filename)
            if month_match and month_match.group(1) in ['Jan', 'Feb', 'Mar']:
                fiscal_year = calendar_year - 1
            else:
                fiscal_year = calendar_year
            # Return last two digits of fiscal year with FY prefix
            return f"FY{str(fiscal_year)[-2:]}"
        return None
    
    def _determine_call_type(self, text):
        """
        Determine the type of earnings call (quarterly, annual, etc.).
        
        Args:
            text (str): The transcript text.
            
        Returns:
            str: Call type.
        """
        first_part = text[:1000].lower()
        if 'annual' in first_part or 'full year' in first_part:
            return 'Annual'
        elif 'quarter' in first_part or 'q1' in first_part or 'q2' in first_part or 'q3' in first_part or 'q4' in first_part:
            return 'Quarterly'
        else:
            return 'Unknown'
    
    def chunk_text(self, text, chunk_size=1000, overlap=200):
        """
        Split text into overlapping chunks.
        
        Args:
            text (str): The text to chunk.
            chunk_size (int): The size of each chunk.
            overlap (int): The overlap between chunks.
            
        Returns:
            list: List of text chunks.
        """
        if not text:
            return []
            
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunks.append(text[start:end])
            start += chunk_size - overlap
            
        return chunks
    
    def process_all_pdfs(self, output_dir="processed", chunk_size=1000, overlap=200):
        """
        Process all PDF files in the data directory and save the results to JSON files.
        
        Args:
            output_dir (str): Directory to save the output JSON files.
            chunk_size (int): Size of text chunks.
            overlap (int): Overlap between chunks.
            
        Returns:
            dict: Dictionary mapping company names to lists of processed documents.
        """
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        all_documents = {}
        
        for company in self.companies:
            company_documents = []
            company_dir = os.path.join(self.data_dir, company)
            pdf_files = [f for f in os.listdir(company_dir) if f.endswith('.pdf')]
            
            print(f"Processing {len(pdf_files)} files for {company}...")
            
            for pdf_file in tqdm(pdf_files):
                pdf_path = os.path.join(company_dir, pdf_file)
                
                # Extract metadata
                report_date = self.extract_date_from_filename(pdf_file)
                
                # Extract text
                text = self.extract_text_from_pdf(pdf_path)
                
                if not text:
                    continue
                
                # Extract management team and questions
                management_team = self.extract_management_team(text)
                questions = self.extract_analyst_questions(text)
                
                # Create document with metadata
                document = {
                    "company": company,
                    "report_date": report_date,
                    "filename": pdf_file,
                    "management_team": management_team,
                    "analyst_questions": questions,
                    "quarter": self._extract_quarter_from_text(text) or self._extract_quarter_from_filename(pdf_file),
                    "fiscal_year": self._extract_fiscal_year_from_text(text) or self._extract_fiscal_year_from_filename(pdf_file),
                    "call_type": self._determine_call_type(text),
                    "full_text": text,
                    "chunks": []
                }
                
                # Create text chunks
                chunks = self.chunk_text(text, chunk_size, overlap)
                for i, chunk in enumerate(chunks):
                    document["chunks"].append({
                        "chunk_id": f"{company}_{report_date}_{i}",
                        "text": chunk,
                        "metadata": {
                            "company": company,
                            "report_date": report_date,
                            "chunk_index": i
                        }
                    })
                
                company_documents.append(document)
            
            # Save company data to a separate JSON file
            company_output_path = os.path.join(output_dir, f"{company.lower()}_processed_data.json")
            with open(company_output_path, 'w', encoding='utf-8') as f:
                json.dump(company_documents, f, ensure_ascii=False, indent=2)
            
            print(f"Processed data for {company} saved to {company_output_path}")
            all_documents[company] = company_documents
            
            # Also create a summary file with just metadata (no full text or chunks)
            summary_documents = []
            for doc in company_documents:
                summary_doc = {
                    "company": doc["company"],
                    "report_date": doc["report_date"],
                    "filename": doc["filename"],
                    "management_team": doc["management_team"],
                    "analyst_questions": doc["analyst_questions"],
                    "quarter": doc.get("quarter", "Unknown"),
                    "fiscal_year": doc.get("fiscal_year", "Unknown"),
                    "call_type": doc.get("call_type", "Unknown"),
                    "chunks_count": len(doc["chunks"])
                }
                summary_documents.append(summary_doc)
                
            summary_output_path = os.path.join(output_dir, f"{company.lower()}_summary.json")
            with open(summary_output_path, 'w', encoding='utf-8') as f:
                json.dump(summary_documents, f, ensure_ascii=False, indent=2)
            
            print(f"Summary data for {company} saved to {summary_output_path}")
        
        # Create a combined index file
        index_data = {
            "companies": list(all_documents.keys()),
            "total_documents": sum(len(docs) for docs in all_documents.values()),
            "company_stats": {
                company: len(docs) for company, docs in all_documents.items()
            },
            "processed_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        index_path = os.path.join(output_dir, "index.json")
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)
            
        print(f"Index data saved to {index_path}")
        return all_documents

if __name__ == "__main__":
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Navigate to the project root directory
    root_dir = os.path.dirname(current_dir)
    # Set paths for data and processed directories
    data_dir = os.path.join(root_dir, "data")
    processed_dir = os.path.join(root_dir, "processed")
    
    processor = PDFProcessor(data_dir)
    processor.process_all_pdfs(processed_dir)
