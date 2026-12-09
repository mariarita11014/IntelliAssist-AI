from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules.text_cleaner import clean_text


def split_documents(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    documents = []
    for item in extracted_data:
        cleaned_content = clean_text(item["content"])
        if cleaned_content:
            documents.append(Document(
                page_content=cleaned_content,
                metadata={"source": item["source"], "page": item["page"]},
            ))
    return text_splitter.split_documents(documents)
