# Définition des outils disponibles pour l'agent

from langchain.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from src.config import CHROMA_DIR, EMBEDDING_MODEL, OLLAMA_BASE_URL, RETRIEVER_K


def get_retriever():
    """Initialise le retriever depuis la base vectorielle"""
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})


@tool
def retrieve_documents(query: str) -> str:
    """
    Recherche des documents pertinents dans la base vectorielle.
    Utilise cet outil pour répondre à des questions basées sur les documents.
    """
    retriever = get_retriever()
    docs = retriever.invoke(query)
    
    if not docs:
        return "Aucun document pertinent trouvé."
    
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Inconnu")
        page = doc.metadata.get("page", "?")
        results.append(f"[Doc {i}] Source: {source} | Page: {page}\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)


@tool
def summarize_topic(topic: str) -> str:
    """
    Résume un sujet spécifique en cherchant dans les documents.
    Utilise cet outil pour des demandes de résumé ou d'explication.
    """
    retriever = get_retriever()
    docs = retriever.invoke(f"résumé explication {topic}")
    
    if not docs:
        return f"Aucune information trouvée sur: {topic}"
    
    content = "\n".join([doc.page_content for doc in docs])
    return f"Informations trouvées sur '{topic}':\n\n{content}"


# Liste de tous les outils disponibles
tools = [retrieve_documents, summarize_topic]