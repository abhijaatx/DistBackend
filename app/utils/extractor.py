import io
from fastapi import UploadFile, HTTPException
from pypdf import PdfReader
from docx import Document

class TextExtractor:
    @staticmethod
    async def extract(file: UploadFile) -> str:
        # 1. Read the file into memory
        content = await file.read()
        file_obj = io.BytesIO(content)
        
        filename = file.filename.lower()
        text = ""

        try:
            # A. Handle PDF
            if filename.endswith(".pdf"):
                reader = PdfReader(file_obj)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            
            # B. Handle Word (.docx)
            elif filename.endswith(".docx"):
                doc = Document(file_obj)
                for para in doc.paragraphs:
                    text += para.text + "\n"
            
            # C. Handle Plain Text (.txt, .md)
            elif filename.endswith(".txt") or filename.endswith(".md"):
                text = content.decode("utf-8")
            
            else:
                raise HTTPException(status_code=400, detail="Unsupported file format. Use PDF, DOCX, or TXT.")

        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to extract text: {str(e)}")
            
        # Clean up whitespace
        return text.strip()