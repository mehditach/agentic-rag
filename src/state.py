# Définition du State LangGraph — mémoire partagée entre tous les nœuds

from typing import Annotated, List
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Historique des messages (user + assistant)
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Question posée par l'utilisateur
    question: str
    
    # Documents récupérés par le retriever
    documents: List[str]
    
    # Réponse finale générée
    answer: str
    
    # Nombre d'itérations (pour éviter les boucles infinies)
    iterations: int