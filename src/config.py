# Configuration générale du système Agentic RAG

# Modèle LLM local via Ollama
LLM_MODEL = "mistral:7b"

# Modèle d'embeddings local via Ollama
EMBEDDING_MODEL = "nomic-embed-text"

# URL du serveur Ollama
OLLAMA_BASE_URL = "http://localhost:11434"

# Chemin vers les documents PDF
DATA_DIR = "data"

# Chemin vers la base vectorielle Chroma
CHROMA_DIR = "chroma_db"

# Nombre de documents récupérés par le retriever
RETRIEVER_K = 4

# Température du LLM (0 = déterministe, 1 = créatif)
LLM_TEMPERATURE = 0.1