import chromadb
from sentence_transformers import SentenceTransformer


def retrieve_documents(query, top_k=3):

    # Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path="chroma_db"
    )

    # Get our collection
    collection = client.get_collection(
        name="ai_ml_notes"
    )

    # Convert user question into embedding
    query_embedding = model.encode(
        query
    ).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


if __name__ == "__main__":

    question = "What is supervised learning?"

    results = retrieve_documents(question)

    print("\nQuestion:")
    print(question)

    print("\nRetrieved Documents:")

    for i, document in enumerate(results["documents"][0]):

        print("\n" + "=" * 60)
        print(f"Result {i + 1}")
        print("=" * 60)

        print(document)

        page = results["metadatas"][0][i]["page_number"]

        print(f"\nPage: {page}")