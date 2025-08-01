import os
import re
import pandas as pd
import pypdf
import io
from tabula import read_pdf
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

class PDFDataExtractor:
    """
    A class for extracting financial data from PDF documents,
    particularly focusing on MoneyControl PDFs containing Nifty and Sensex data.
    """
    
    def __init__(self):
        """Initialize the PDF Data Extractor."""
        pass
    
    def extract_tables(self, pdf_file, pages: str = "all") -> List[pd.DataFrame]:
        """
        Extract all tables from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            pages: Page numbers to extract tables from (e.g. "1,3,4" or "all")
            
        Returns:
            List of pandas DataFrames containing extracted tables
        """
        try:
            # Extract tables using tabula
            tables = read_pdf(pdf_file, pages=pages, multiple_tables=True)
            return tables
        except Exception as e:
            print(f"Error extracting tables: {str(e)}")
            return []
    
    def extract_nifty_sensex_data(self, pdf_file, pages: str = "all") -> Dict[str, pd.DataFrame]:
        """
        Extract Nifty and Sensex specific data from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            pages: Page numbers to extract data from (e.g. "1,3,4" or "all")
            
        Returns:
            Dictionary containing extracted dataframes for Nifty and Sensex data
        """
        tables = self.extract_tables(pdf_file, pages)
        results = {}
        
        # Process each table to identify Nifty/Sensex data
        for i, table in enumerate(tables):
            # Check if table is related to Nifty
            if any(col for col in table.columns if 'nifty' in str(col).lower()):
                results[f'nifty_table_{i}'] = self._clean_financial_table(table)
            
            # Check if table is related to Sensex
            elif any(col for col in table.columns if 'sensex' in str(col).lower()):
                results[f'sensex_table_{i}'] = self._clean_financial_table(table)
            
            # Check table content for Nifty/Sensex references
            elif table.shape[0] > 0 and table.shape[1] > 0:
                table_str = table.to_string().lower()
                if 'nifty' in table_str:
                    results[f'nifty_related_table_{i}'] = self._clean_financial_table(table)
                elif 'sensex' in table_str:
                    results[f'sensex_related_table_{i}'] = self._clean_financial_table(table)
        
        return results
    
    def extract_financial_metrics(self, pdf_file, pages: str = "all") -> Dict[str, Any]:
        """
        Extract key financial metrics from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            pages: Page numbers to extract data from (e.g. "1,3,4" or "all")
            
        Returns:
            Dictionary containing extracted financial metrics
        """
        # Extract text from PDF
        text = self._extract_text(pdf_file, pages)
        
        # Define patterns for financial metrics
        patterns = {
            'market_cap': r'market\s+cap.*?(\d+[\d\.,]+\s*(?:cr|mn|bn|lakhs?|crores?)?)',
            'pe_ratio': r'(?:p[/]?e|price[/-]earning).*?(\d+\.?\d*)',
            'eps': r'eps.*?(\d+\.?\d*)',
            'roe': r'roe.*?(\d+\.?\d*)\s*%',
            'dividend_yield': r'dividend\s+yield.*?(\d+\.?\d*)\s*%',
            'book_value': r'book\s+value.*?(\d+\.?\d*)',
            'debt_to_equity': r'debt[/-]equity.*?(\d+\.?\d*)',
        }
        
        # Extract metrics
        metrics = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metrics[key] = match.group(1)
        
        return metrics
    
    def extract_all_data(self, pdf_file, pages: str = "all") -> Dict[str, Any]:
        """
        Extract all available data from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            pages: Page numbers to extract data from (e.g. "1,3,4" or "all")
            
        Returns:
            Dictionary containing all extracted data
        """
        result = {
            'tables': self.extract_tables(pdf_file, pages),
            'nifty_sensex_data': self.extract_nifty_sensex_data(pdf_file, pages),
            'financial_metrics': self.extract_financial_metrics(pdf_file, pages),
            'text': self._extract_text(pdf_file, pages),
            'metadata': self._extract_metadata(pdf_file)
        }
        return result
    
    def _extract_text(self, pdf_file, pages: str = "all") -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            pages: Page numbers to extract text from (e.g. "1,3,4" or "all")
            
        Returns:
            Extracted text as a string
        """
        try:
            # Open the PDF file
            if isinstance(pdf_file, (str, bytes)):
                reader = pypdf.PdfReader(pdf_file)
            else:
                reader = pypdf.PdfReader(pdf_file)
            
            # Extract text from specified pages
            text = ""
            if pages == "all":
                pages = range(len(reader.pages))
            else:
                # Parse pages string (e.g. "1,3,4" -> [0, 2, 3])
                pages = [int(p) - 1 for p in pages.split(",")]
            
            for i in pages:
                if i < len(reader.pages):
                    text += reader.pages[i].extract_text() + "\n\n"
            
            return text
        except Exception as e:
            print(f"Error extracting text: {str(e)}")
            return ""
    
    def _extract_metadata(self, pdf_file) -> Dict[str, Any]:
        """
        Extract metadata from a PDF file.
        
        Args:
            pdf_file: The PDF file (path or file-like object)
            
        Returns:
            Dictionary containing PDF metadata
        """
        try:
            if isinstance(pdf_file, (str, bytes)):
                reader = pypdf.PdfReader(pdf_file)
            else:
                reader = pypdf.PdfReader(pdf_file)
            
            metadata = {}
            if reader.metadata:
                for key, value in reader.metadata.items():
                    metadata[key] = value
            
            # Add basic document info
            metadata['page_count'] = len(reader.pages)
            
            return metadata
        except Exception as e:
            print(f"Error extracting metadata: {str(e)}")
            return {}
    
    def _clean_financial_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess a financial table.
        
        Args:
            df: DataFrame containing financial data
            
        Returns:
            Cleaned DataFrame
        """
        # Create a copy to avoid modifying the original
        cleaned_df = df.copy()
        
        # Fill NaN values with empty string
        cleaned_df = cleaned_df.fillna('')
        
        # Remove % symbols and convert to numeric where possible
        for col in cleaned_df.columns:
            if cleaned_df[col].dtype == object:
                # Try to convert columns with percentage symbols
                try:
                    cleaned_df[col] = cleaned_df[col].astype(str).str.replace('%', '').str.strip()
                    cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='ignore')
                except:
                    pass
        
        # Remove empty rows and columns
        cleaned_df = cleaned_df.loc[:, ~cleaned_df.columns.str.contains('^Unnamed')]
        cleaned_df = cleaned_df.loc[~(cleaned_df.astype(str) == '').all(axis=1)]
        
        return cleaned_df

# Example usage
if __name__ == "__main__":
    extractor = PDFDataExtractor()
    # Example: extractor.extract_all_data("path/to/financial_report.pdf")
