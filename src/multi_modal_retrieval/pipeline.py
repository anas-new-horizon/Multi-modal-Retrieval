from dotenv import load_dotenv
from langchain_chroma import Chroma

from multi_modal_retrieval.questions import HybridRetriever
from multi_modal_retrieval.utils.model_factory import (
    create_embedder,
    create_llm,
    load_model_config,
)
from multi_modal_retrieval.utils.setup import Paths
from multi_modal_retrieval.vectordb.vectordb import run_db

load_dotenv()

model_config = load_model_config()
embedding_model = create_embedder(model_config["embedding"])


# IF NO CORRESPONDING VECTOR DATABASE EXISTS, BUILD IT FROM SCRATCH
vectordb_path = Paths().chroma_directory(model_config["embedding"]["model"])
if not vectordb_path.exists() or not any(vectordb_path.iterdir()):
    store = run_db(embedding_model, model_config)
else:
    store = Chroma(
        collection_name="tatdqa_dev",
        persist_directory=str(vectordb_path),
        embedding_function=embedding_model,
    )
    if store._collection.count() == 0:
        store = run_db(embedding_model, model_config)

question = "What was the change in finance leases between 2022 and 2023"


retriever = HybridRetriever(store)
context = retriever.retrieve(question, candidate_count=20)


prompt = f"""Answer the question using only the retrieved context.
Question:
{question}

Retrieved context:
{context}
"""

llm = create_llm(model_config["llm"])

response = llm.invoke(prompt)

print("Prompt:", prompt)
print("Answer:", response.content)
