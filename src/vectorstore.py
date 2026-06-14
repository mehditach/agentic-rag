# Ingestion et vectorisation des documents PDF

import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from src.config import DATA_DIR, CHROMA_DIR, EMBEDDING_MODEL, OLLAMA_BASE_URL


def load_documents():
    """Charge tous les PDFs depuis le dossier data/"""
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    print(f"✅ {len(documents)} pages chargées depuis {DATA_DIR}/")
    return documents


def split_documents(documents):
    """Découpe les documents en chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ {len(chunks)} chunks créés")
    return chunks


def get_embeddings():
    """Initialise le modèle d'embeddings Ollama"""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )


def create_vectorstore(chunks):
    """Crée et sauvegarde la base vectorielle Chroma"""
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"✅ Vectorstore créé dans {CHROMA_DIR}/")
    return vectorstore


def load_vectorstore():
    """Charge une base vectorielle existante"""
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    print(f"✅ Vectorstore chargé depuis {CHROMA_DIR}/")
    return vectorstore


def get_vectorstore():
    """Crée ou charge la base vectorielle selon si elle existe déjà"""
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        return load_vectorstore()
    else:
        documents = load_documents()
        chunks = split_documents(documents)
        return create_vectorstore(chunks)