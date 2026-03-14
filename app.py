from sentence_transformers import SentenceTransformer
import numpy as np

documents = [
    "Machine learning is a field of artificial intelligence",
    "Deep learning uses neural networks",
    "Python is widely used in data science",
    "Vector databases enable semantic search",
    "Artificial intelligence powers modern applications"
]

model = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = model.encode(documents)

query = input("Enter your search query: ")

query_embedding = model.encode([query])

scores = np.dot(doc_embeddings, query_embedding.T)

best_match = np.argmax(scores)

print("\nMost relevant result:")
print(documents[best_match])