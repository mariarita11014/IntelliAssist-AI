from langchain_community.vectorstores import FAISS

from modules.embedding_model import get_embedding_model


def create_vector_store(chunks):
    embedding_model = get_embedding_model()
    return FAISS.from_documents(documents=chunks, embedding=embedding_model)


def save_vector_store(vector_store, folder_path):
    vector_store.save_local(folder_path)


def load_vector_store(folder_path):
    """Load only a FAISS folder created and trusted by this application."""
    embedding_model = get_embedding_model()
    return FAISS.load_local(
        folder_path,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
