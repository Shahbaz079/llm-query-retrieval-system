import nltk
from pathlib import Path

# Force nltk to use the correct data path
nltk_data_path = str(Path.home() / "AppData" / "Roaming" / "nltk_data")
nltk.data.path.append(nltk_data_path)

# Download if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', download_dir=nltk_data_path)


import requests
import fitz  # PyMuPDF
import pdfplumber
from docx import Document
import extract_msg
import email
from email import policy
import re

from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import tempfile
import os



logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document parsing and text extraction from various formats."""
    
    def __init__(self):
        self.supported_formats = {
            'pdf': self._extract_pdf,
            'docx': self._extract_docx,
            'email': self._extract_email,
            'txt': self._extract_txt
        }
    
    async def fetch_blob_content(self, url: str) -> bytes:
        """Fetch content from blob URL or file URL."""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.content
        except Exception as e:
            logger.error(f"Failed to fetch blob content from {url}: {e}")
            raise ValueError(f"Failed to fetch content from URL: {e}")
    
    def extract_text(self, content: bytes, file_type: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Extract text from document content."""
        if file_type not in self.supported_formats:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        try:
            return self.supported_formats[file_type](content, metadata or {})
        except Exception as e:
            logger.error(f"Failed to extract text from {file_type}: {e}")
            raise ValueError(f"Failed to extract text from {file_type}: {e}")
    
    def _extract_pdf(self, content: bytes, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from PDF using PyMuPDF and pdfplumber."""
        text_chunks = []
        
        # Try PyMuPDF first
        try:
            doc = fitz.open(stream=content, filetype="pdf")
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    text_chunks.append({
                        'text': text.strip(),
                        'page_number': page_num + 1,
                        'section': self._extract_section_heading(text)
                    })
            doc.close()
        except Exception as e:
            logger.warning(f"PyMuPDF failed, trying pdfplumber: {e}")
        
        # Fallback to pdfplumber if PyMuPDF fails
        if not text_chunks:
            try:
                with pdfplumber.open(content) as pdf:
                    for page_num, page in enumerate(pdf.pages):
                        text = page.extract_text()
                        if text and text.strip():
                            text_chunks.append({
                                'text': text.strip(),
                                'page_number': page_num + 1,
                                'section': self._extract_section_heading(text)
                            })
            except Exception as e:
                logger.error(f"pdfplumber also failed: {e}")
                raise
        
        return {
            'chunks': text_chunks,
            'total_pages': len(text_chunks),
            'file_type': 'pdf'
        }
    
    def _extract_docx(self, content: bytes, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from DOCX file."""
        text_chunks = []
        
        try:
            # Save content to temporary file
            with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as tmp_file:
                tmp_file.write(content)
                tmp_file_path = tmp_file.name
            
            doc = Document(tmp_file_path)
            
            current_section = "Document"
            current_text = ""
            
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if not text:
                    continue
                
                # Check if this is a heading
                if paragraph.style.name.startswith('Heading'):
                    # Save previous section if it has content
                    if current_text.strip():
                        text_chunks.append({
                            'text': current_text.strip(),
                            'section': current_section
                        })
                    
                    current_section = text
                    current_text = text + "\n"
                else:
                    current_text += text + "\n"
            
            # Add the last section
            if current_text.strip():
                text_chunks.append({
                    'text': current_text.strip(),
                    'section': current_section
                })
            
            # Clean up temporary file
            os.unlink(tmp_file_path)
            
        except Exception as e:
            logger.error(f"Failed to extract DOCX content: {e}")
            raise
        
        return {
            'chunks': text_chunks,
            'total_sections': len(text_chunks),
            'file_type': 'docx'
        }
    
    def _extract_email(self, content: bytes, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from email file."""
        text_chunks = []
        
        try:
            # Try extract-msg first (for .msg files)
            try:
                with tempfile.NamedTemporaryFile(suffix='.msg', delete=False) as tmp_file:
                    tmp_file.write(content)
                    tmp_file_path = tmp_file.name
                
                msg = extract_msg.Message(tmp_file_path)
                subject = msg.subject or "No Subject"
                body = msg.body or ""
                
                text_chunks.append({
                    'text': f"Subject: {subject}\n\n{body}",
                    'section': 'Email Content'
                })
                
                os.unlink(tmp_file_path)
                
            except Exception:
                # Fallback to email module
                email_message = email.message_from_bytes(content, policy=policy.default)
                subject = email_message.get('subject', 'No Subject')
                body = ""
                
                if email_message.is_multipart():
                    for part in email_message.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_content()
                            break
                else:
                    body = email_message.get_content()
                
                text_chunks.append({
                    'text': f"Subject: {subject}\n\n{body}",
                    'section': 'Email Content'
                })
                
        except Exception as e:
            logger.error(f"Failed to extract email content: {e}")
            raise
        
        return {
            'chunks': text_chunks,
            'file_type': 'email'
        }
    
    def _extract_txt(self, content: bytes, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract text from plain text file."""
        try:
            text = content.decode('utf-8', errors='ignore')
            return {
                'chunks': [{
                    'text': text,
                    'section': 'Document Content'
                }],
                'file_type': 'txt'
            }
        except Exception as e:
            logger.error(f"Failed to extract text content: {e}")
            raise
    
    def _extract_section_heading(self, text: str) -> str:
        """Extract section heading from text."""
        lines = text.split('\n')
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if line and len(line) < 100 and not line.isdigit():
                # Simple heuristic for headings
                if line.isupper() or line.endswith(':') or len(line.split()) <= 8:
                    return line
        return "Document Section"


class TextChunker:
    """Handles text chunking for optimal embedding and retrieval."""
    
    def __init__(self, chunk_size: int = 300, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks."""
        if not text.strip():
            return []
        
        # Clean and normalize text
        text = self._clean_text(text)
        
        # Split into sentences first
        sentences = nltk.sent_tokenize(text)
        
        chunks = []
        current_chunk = ""
        chunk_metadata = metadata or {}
        
        for sentence in sentences:
            # If adding this sentence would exceed chunk size
            if len(current_chunk + " " + sentence) > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append({
                    'text': current_chunk.strip(),
                    'metadata': chunk_metadata.copy()
                })
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk += " " + sentence
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': chunk_metadata.copy()
            })
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', '', text)
        return text.strip()
    
    def _get_overlap_text(self, text: str) -> str:
        """Get the last part of text for overlap."""
        words = text.split()
        if len(words) <= self.overlap:
            return text
        
        return " ".join(words[-self.overlap:])


# Global instances
document_processor = DocumentProcessor()
text_chunker = TextChunker() 