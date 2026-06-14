from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

def generate_report():
    doc = SimpleDocTemplate(
        "Rapport_Agentic_RAG.pdf",
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=16, spaceAfter=12, alignment=TA_CENTER)
    h1_style = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=13, spaceAfter=8, textColor=colors.HexColor('#2E4057'))
    h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=11, spaceAfter=6, textColor=colors.HexColor('#048A81'))
    body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, spaceAfter=6, alignment=TA_JUSTIFY, leading=14)
    center_style = ParagraphStyle('Center', parent=styles['Normal'], fontSize=10, alignment=TA_CENTER)

    story = []

    # Titre
    story.append(Paragraph("Système RAG Agentique avec LangGraph", title_style))
    story.append(Paragraph("Rapport individuel — Master IIBDCC", center_style))
    story.append(Paragraph("Module : Systèmes Multi-Agents et IAD", center_style))
    story.append(Spacer(1, 0.5*cm))

    # 1. Introduction
    story.append(Paragraph("1. Introduction et Démarche", h1_style))
    story.append(Paragraph(
        "Ce projet consiste à concevoir et implémenter un système RAG Agentique (Retrieval-Augmented Generation) "
        "complet en utilisant LangGraph. L'objectif est de développer un agent intelligent capable de répondre "
        "à des questions complexes à partir d'une base documentaire dans le domaine de l'informatique. "
        "La base documentaire est constituée de trois articles scientifiques fondamentaux : "
        "le papier original sur l'attention (Attention is All You Need), le papier RAG de Lewis et al., "
        "et le papier ReAct sur le raisonnement et l'action dans les agents.", body_style))

    story.append(Paragraph("Stack technique utilisée :", h2_style))
    story.append(Paragraph("• LLM : Mistral 7B via Ollama (100% local, sans clé API)", body_style))
    story.append(Paragraph("• Embeddings : nomic-embed-text via Ollama", body_style))
    story.append(Paragraph("• Vectorstore : ChromaDB (persistance locale)", body_style))
    story.append(Paragraph("• Framework : LangGraph + LangChain", body_style))
    story.append(Spacer(1, 0.3*cm))

    # 2. Architecture
    story.append(Paragraph("2. Architecture du Système", h1_style))
    story.append(Paragraph(
        "Le système est organisé de manière modulaire en plusieurs composants distincts :", body_style))

    story.append(Paragraph("2.1 Prétraitement et Vectorisation", h2_style))
    story.append(Paragraph(
        "Les PDFs sont chargés via PyPDFLoader et découpés en chunks de 500 tokens avec un overlap de 50 tokens "
        "grâce à RecursiveCharacterTextSplitter. Les embeddings sont générés par nomic-embed-text et stockés "
        "dans ChromaDB. La base contient 507 chunks issus de 67 pages de documents.", body_style))

    story.append(Paragraph("2.2 Outils RAG", h2_style))
    story.append(Paragraph(
        "Deux outils LangChain sont développés : retrieve_documents pour la recherche sémantique "
        "dans la base vectorielle (top-k=4), et summarize_topic pour la génération de résumés "
        "thématiques. Ces outils sont intégrés dans le graphe LangGraph.", body_style))

    story.append(Paragraph("2.3 Graphe LangGraph", h2_style))
    story.append(Paragraph(
        "Le graphe est composé de deux nœuds principaux : agent_node (raisonnement et génération) "
        "et tool_node (exécution des outils). La fonction should_continue détermine le flux conditionnel "
        "entre les nœuds. MemorySaver assure la persistance de l'historique des conversations. "
        "Le point d'entrée est agent_node, avec une boucle agent → tools → agent jusqu'à convergence.", body_style))
    story.append(Spacer(1, 0.3*cm))

    # 3. Évaluation
    story.append(Paragraph("3. Résultats de l'Évaluation", h1_style))
    story.append(Paragraph(
        "Le système a été évalué sur 20 questions : 10 simples et 10 complexes. "
        "Voici les résultats obtenus :", body_style))

    # Tableau résultats
    data = [
        ['Catégorie', 'Nb Questions', 'Temps Moyen', 'Qualité'],
        ['Questions Simples', '10', '127.34s', 'Bonne'],
        ['Questions Complexes', '10', '199.44s', 'Satisfaisante'],
    ]

    table = Table(data, colWidths=[4.5*cm, 3.5*cm, 3.5*cm, 3.5*cm])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2E4057')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#F0F4F8'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("Exemples de questions et réponses :", h2_style))
    story.append(Paragraph(
        "Q: What is RAG? — R: Le système a correctement identifié RAG comme Retrieval-Augmented Generation, "
        "en s'appuyant sur les documents pour fournir une définition précise incluant le mécanisme "
        "de récupération et de génération.", body_style))
    story.append(Paragraph(
        "Q: How does RAG combine retrieval and generation? — R: Réponse détaillée expliquant "
        "l'architecture RAG-Sequence vs RAG-Token, avec références aux documents sources.", body_style))
    story.append(Spacer(1, 0.3*cm))

    # 4. Limites
    story.append(Paragraph("4. Limites et Pistes d'Amélioration", h1_style))
    story.append(Paragraph("Limites identifiées :", h2_style))
    story.append(Paragraph(
        "• Temps de réponse élevé (127-199s) dû à l'exécution sur CPU sans GPU dédié. "
        "• Le modèle Mistral 7B ne supporte pas nativement le tool calling LangChain, "
        "nécessitant une approche de retrieval direct. "
        "• La base documentaire limitée à 3 PDFs restreint la couverture thématique. "
        "• Absence d'évaluation automatique de la pertinence (métriques RAGAS).", body_style))

    story.append(Paragraph("Pistes d'amélioration :", h2_style))
    story.append(Paragraph(
        "• Utiliser un GPU pour réduire les temps de réponse de 10x. "
        "• Intégrer un modèle avec meilleur support tool calling (llama3.1, GPT-4). "
        "• Enrichir la base documentaire avec plus de sources. "
        "• Ajouter des métriques RAGAS (faithfulness, answer relevancy, context precision). "
        "• Implémenter un reranker pour améliorer la pertinence des documents récupérés.", body_style))

    doc.build(story)
    print("✅ Rapport généré : Rapport_Agentic_RAG.pdf")

if __name__ == "__main__":
    generate_report()