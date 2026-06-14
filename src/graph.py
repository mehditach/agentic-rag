# Construction du graphe LangGraph

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from src.state import AgentState
from src.nodes import agent_node, tool_node, should_continue


def build_graph():
    """Construit et compile le graphe LangGraph"""
    
    # Initialisation du graphe avec le state
    graph = StateGraph(AgentState)
    
    # Ajout des nœuds
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    
    # Point d'entrée
    graph.set_entry_point("agent")
    
    # Edge conditionnel depuis agent
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END
        }
    )
    
    # Edge fixe : après tools → retour à agent
    graph.add_edge("tools", "agent")
    
    # Mémoire pour garder l'historique des conversations
    memory = MemorySaver()
    
    # Compilation du graphe
    app = graph.compile(checkpointer=memory)
    print("✅ Graphe LangGraph compilé avec succès")
    
    return app


def visualize_graph(app):
    """Visualise le graphe et sauvegarde en PNG"""
    try:
        png_data = app.get_graph().draw_mermaid_png()
        with open("graph_visualization.png", "wb") as f:
            f.write(png_data)
        print("✅ Graphe sauvegardé dans graph_visualization.png")
    except Exception as e:
        print(f"⚠️ Visualisation non disponible: {e}")
        # Affichage en mode texte
        print(app.get_graph().draw_mermaid())