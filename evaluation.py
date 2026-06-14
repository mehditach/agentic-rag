# Évaluation du système Agentic RAG
# 10 questions simples + 10 questions complexes

import time
from langchain_core.messages import HumanMessage
from src.vectorstore import get_vectorstore
from src.graph import build_graph

# Questions simples
SIMPLE_QUESTIONS = [
    "What is RAG?",
    "What is LangGraph?",
    "What is an embedding?",
    "What is a vector database?",
    "What is a transformer?",
    "What is attention mechanism?",
    "What is a language model?",
    "What is retrieval in NLP?",
    "What is LangChain?",
    "What is a knowledge base?"
]

# Questions complexes
COMPLEX_QUESTIONS = [
    "How does RAG combine retrieval and generation to improve answer quality?",
    "What are the differences between RAG-Sequence and RAG-Token models?",
    "How does the ReAct framework combine reasoning and acting in AI agents?",
    "What are the limitations of RAG systems and how can they be improved?",
    "How does dense retrieval differ from sparse retrieval methods like BM25?",
    "Explain how the attention mechanism works in transformer architecture.",
    "What role does the retriever play in a RAG pipeline and how is it trained?",
    "How can LangGraph be used to build stateful multi-agent systems?",
    "What are the evaluation metrics used to assess RAG system performance?",
    "How does in-context learning relate to retrieval-augmented generation?"
]


def evaluate(app, questions, category):
    """Évalue le système sur une liste de questions"""
    results = []

    print(f"\n{'='*60}")
    print(f"📊 ÉVALUATION — {category}")
    print(f"{'='*60}")

    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {question}")

        start = time.time()

        config = {"configurable": {"thread_id": f"{category}_{i}"}}
        inputs = {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "documents": [],
            "answer": "",
            "iterations": 0
        }

        result = app.invoke(inputs, config=config)
        elapsed = round(time.time() - start, 2)

        answer = result["messages"][-1].content
        print(f"⏱️  Temps: {elapsed}s")
        print(f"✅ Réponse: {answer[:200]}...")

        results.append({
            "question": question,
            "answer": answer,
            "time": elapsed
        })

    return results


def main():
    print("🚀 Démarrage de l'évaluation...")

    # Chargement
    get_vectorstore()
    app = build_graph()

    # Évaluation
    simple_results = evaluate(app, SIMPLE_QUESTIONS, "QUESTIONS SIMPLES")
    complex_results = evaluate(app, COMPLEX_QUESTIONS, "QUESTIONS COMPLEXES")

    # Résumé
    print(f"\n{'='*60}")
    print("📈 RÉSUMÉ")
    print(f"{'='*60}")

    simple_times = [r["time"] for r in simple_results]
    complex_times = [r["time"] for r in complex_results]

    print(f"Questions simples  — Temps moyen: {round(sum(simple_times)/len(simple_times), 2)}s")
    print(f"Questions complexes — Temps moyen: {round(sum(complex_times)/len(complex_times), 2)}s")
    print(f"\n✅ Évaluation terminée !")


if __name__ == "__main__":
    main()