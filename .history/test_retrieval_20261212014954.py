
from app import docsearch

query = "Headache self-care, hydration, sleep, posture, triggers, treatment and warning signs"

for k in [5, 7, 10, 15]:
    print(f"\n\n{'#' * 65}")
    print(f"RETRIEVAL TEST: k={k}")
    print(f"{'#' * 65}")

    docs = docsearch.similarity_search_with_score(
        query,
        k=k
    )

    for i, (doc, score) in enumerate(docs, start=1):
        print(f"\nDOCUMENT {i} | SCORE: {score}")
        print(f"SOURCE: {doc.metadata.get('source', 'Unknown')}")
        print(doc.page_content[:700])
