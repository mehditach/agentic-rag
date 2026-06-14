# Point d'entrée principal du système Agentic RAG

from langchain_core.messages import HumanMessage
from src.vectorstore import get_vectorstore
from src.graph import build_graph, visualize_graph


def chat(app, question: str, thread_id: str = "1"):
    """Envoie une question à l'agent et retourne la réponse"""
    
    config = {"configurable": {"thread_id": thread_id}}
    
    inputs = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "documents": [],
        "answer": "",
        "iterations": 0
    }
    
    print(f"\n🧑 Question: {question}")
    print("🤖 Réponse en cours...\n")
    
    result = app.invoke(inputs, config=config)
    
    # Récupération de la dernière réponse
    last_message = result["messages"][-1]
    print(f"✅ Réponse: {last_message.content}")
    
    return last_message.content


def main():
    print("🚀 Démarrage du système Agentic RAG...")
    
    # Étape 1 : Chargement/création de la base vectorielle
    print("\n📚 Chargement de la base documentaire...")
    vectorstore = get_vectorstore()
    
    # Étape 2 : Construction du graphe
    print("\n🔧 Construction du graphe LangGraph...")
    app = build_graph()
    
    # Étape 3 : Visualisation du graphe
    visualize_graph(app)
    
    # Étape 4 : Test avec quelques questions
    print("\n" + "="*50)
    print("💬 MODE CHAT - Tapez 'quit' pour quitter")
    print("="*50)
    
    while True:
        question = input("\n🧑 Votre question: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("👋 Au revoir!")
            break
        if not question:
            continue
        chat(app, question)


if __name__ == "__main__":
    main()