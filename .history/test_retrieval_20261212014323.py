
from app import docsearch

query = "I have a headache. What precautions and self-care steps should I take?"

docs = docsearch.similarity_search_with_score(query, k=10)

for i, (doc, score) in enumerate(docs, start=1):
    print(f"\n{'=' * 60}")
    print(f"DOCUMENT {i}")
    print(f"SCORE: {score}")
    print(f"SOURCE: {doc.metadata.get('source', 'Unknown')}")
    print("\nCONTENT:")
    print(doc.page_content[:1200])
