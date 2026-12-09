from io import BytesIO

from docx import Document
from pypdf import PdfReader


def extract_text(uploaded_file):
    """Extract text and source metadata from an uploaded PDF, TXT, or DOCX file."""
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        pdf = PdfReader(BytesIO(uploaded_file.getvalue()))
        extracted_data = []
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                extracted_data.append({
                    "content": text,
                    "page": page_number,
                    "source": uploaded_file.name,
                })
        return extracted_data

    if file_name.endswith(".txt"):
        text = uploaded_file.getvalue().decode("utf-8", errors="replace")
        return [{"content": text, "page": None, "source": uploaded_file.name}]

    if file_name.endswith(".docx"):
        document = Document(BytesIO(uploaded_file.getvalue()))
        text = "\n".join(
            paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
        )
        return [{"content": text, "page": None, "source": uploaded_file.name}]

    raise ValueError("Unsupported document format. Please upload PDF, TXT, or DOCX.")
