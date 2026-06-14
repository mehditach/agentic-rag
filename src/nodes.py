from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, ToolMessage, AIMessage
from src.config import LLM_MODEL, OLLAMA_BASE_URL, LLM_TEMPERATURE
from src.tools import tools, retrieve_documents, summarize_topic
from src.state import AgentState

llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=LLM_TEMPERATURE
)

llm_with_tools = llm.bind_tools(tools)


def agent_node(state: AgentState) -> AgentState:
    """Nœud principal : l'agent décide quoi faire"""

    system_prompt = SystemMessage(content="""Tu es un assistant intelligent spécialisé en informatique.
Tu as accès à une base documentaire sur LangChain, LangGraph et les systèmes RAG.
Utilise TOUJOURS l'outil retrieve_documents pour répondre aux questions.
Réponds toujours en français avec une réponse complète et précise.""")

    messages = [system_prompt] + state["messages"]
    
    # Récupération automatique des documents
    question = state.get("question", "")
    if question:
        docs = retrieve_documents.invoke({"query": question})
        context_message = SystemMessage(content=f"Documents pertinents trouvés:\n{docs}")
        messages = [system_prompt, context_message] + state["messages"]
    
    response = llm.invoke(messages)

    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1
    }


def tool_node(state: AgentState) -> AgentState:
    """Nœud d'exécution des outils"""

    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        if tool_name == "retrieve_documents":
            result = retrieve_documents.invoke(tool_args)
        elif tool_name == "summarize_topic":
            result = summarize_topic.invoke(tool_args)
        else:
            result = f"Outil inconnu: {tool_name}"

        tool_results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

    return {"messages": tool_results}


def should_continue(state: AgentState) -> str:
    """Décide si l'agent continue ou termine"""

    last_message = state["messages"][-1]

    if state.get("iterations", 0) >= 5:
        return "end"

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "end"