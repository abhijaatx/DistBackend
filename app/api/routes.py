from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from app.schemas.request import GenerationResponse
from app.services.question_generator import generator_service
from typing import List, Optional
import io
import csv
from docx import Document
from pypdf import PdfReader
from pptx import Presentation
import openpyxl
from bs4 import BeautifulSoup

router = APIRouter()

async def _extract_text_from_file(file: UploadFile) -> str:
    content = await file.read()
    filename = file.filename.lower()
    text = ""
    try:
        if filename.endswith((".txt", ".md")):
            text = content.decode("utf-8")
        elif filename.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(content))
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted: text += extracted + "\n"
        elif filename.endswith(".docx"):
            doc = Document(io.BytesIO(content))
            for para in doc.paragraphs: text += para.text + "\n"
        elif filename.endswith(".pptx"):
            prs = Presentation(io.BytesIO(content))
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"): text += shape.text + "\n"
        elif filename.endswith(".xlsx"):
            wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
            for sheet in wb.sheetnames:
                ws = wb[sheet]
                for row in ws.iter_rows(values_only=True):
                    text += " ".join([str(cell) for cell in row if cell is not None]) + "\n"
        elif filename.endswith(".csv"):
            text = content.decode("utf-8")
        elif filename.endswith((".html", ".htm")):
            text = BeautifulSoup(content, 'html.parser').get_text(separator=' ')
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported: {filename}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Read Error: {str(e)}")
    return text

@router.post("/generate", response_model=GenerationResponse)
async def generate(
    # The keys here must match the formData.append() keys in QuizPage.jsx exactly
    version: str = Form(...),            # Added this to catch the model ID
    question_count: int = Form(5),      
    difficulty: str = Form("Medium"),
    text_input: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None)
):
    combined_text = ""
    try:
        if files:
            print(f"📂 Processing {len(files)} file(s)...")
            for file in files:
                combined_text += await _extract_text_from_file(file) + "\n\n"
        
        if text_input and text_input.strip():
            combined_text += text_input + "\n\n"
            
        if not combined_text.strip():
            raise HTTPException(status_code=400, detail="No content provided.")

        # Pass the version (model ID) to the generator service
        print(f"📥 RELAY: Using model {version} for {question_count} questions")
        questions = await generator_service.generate_questions(
            combined_text, 
            question_count, 
            version  # Passing version here
        )
        
        return GenerationResponse(questions=questions, model_used=version)
    
    except Exception as e:
        print(f"Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))