from fastapi import FastAPI, HTTPException, Response, status, Depends, APIRouter
from .. import schemas
from typing import List, Optional
from ..database import client
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
from dateutil import parser
import json
from sklearn.preprocessing import normalize

router = APIRouter(
    prefix="/recc",
    tags=['Recommendation-Model']
)

collection = client.get_or_create_collection("vector_store")
user_collection = client.get_or_create_collection("user_store")
model = SentenceTransformer('all-MiniLM-L6-v2')


def compute_user_embedding(user_id: str, decay: float = 0.5):
    # Get all posts by user
    all_docs = collection.get(include=["embeddings", "metadatas", "documents"])
    posts = []

    for id_, emb, meta in zip(all_docs['ids'], all_docs['embeddings'], all_docs['metadatas']):
        if meta['type'] == 'post' and meta['user_id'] == user_id:
            posts.append((id_, emb, meta))
    
    if not posts:
        return None

    # Sort posts by timestamp (newest first)
    posts_sorted = sorted(posts, key=lambda x: parser.isoparse(x[2]['timestamp']), reverse=True)

    # Exponential decay weights
    embeddings = np.array([p[1] for p in posts_sorted])
    weights = np.exp(-decay * np.arange(len(posts_sorted))).reshape(-1, 1)

    # Weighted average
    weighted_embedding = np.sum(embeddings * weights, axis=0) / np.sum(weights)
    return weighted_embedding / np.linalg.norm(weighted_embedding)


@router.post("/post")
def store_post(data: schemas.PostData):
    timestamp = datetime.utcnow()
    print("done1")
    embedding = model.encode(data.text)
    embedding = embedding / np.linalg.norm(embedding)
    print("done2")

    existing = collection.get(ids=[data.post_id])

    # Add post with timestamp and user_id
    collection.add(
        ids=[data.post_id],
        embeddings=[embedding],
        metadatas=[{"type": "post", "user_id": data.user_id, "timestamp": timestamp.isoformat()}],
        documents=[data.text]
    )
    print("done3")

    return {"message": f"Post {data.post_id} stored."}


@router.delete("/post/{post_id}")
def delete_post(post_id: str):
    collection.delete(ids=[post_id])
    return {"message": f"Post {post_id} deleted successfully."}


@router.post("/user")
def update_user(data: schemas.UserIn):
    # Recompute user embedding as weighted average
    user_emb = compute_user_embedding(data.user_id)
    if user_emb is not None:
        # Delete old user embedding if exists
        existing = user_collection.get(ids=[data.user_id])
        print(existing)
        if existing['ids']:
            user_collection.delete(ids=[data.user_id])
        user_collection.add(
            ids=[data.user_id],
            embeddings=[user_emb],
            metadatas=[{"type": "user"}],
            documents=[f"Weighted embedding for user {data.user_id}"]
        )
    else:
        raise HTTPException(status_code=status.HTTP_204_NO_CONTENT, detail=f"No posts found under this user")
    return {"message": f"Embedding for User with id: {data.user_id} has been updated"}


@router.delete("/user/{user_id}")
def delete_user(user_id: str):
    user_collection.delete(ids=[user_id])
    return {"message": f"User {user_id} deleted successfully."}


@router.post("/contrast_search")
def contrast_search(query: schemas.QueryData):
    existing_emb = user_collection.get(ids=[query.user_id], include=["embeddings", "metadatas", "documents"])
    user_embedding = existing_emb["embeddings"][0]
    emb = np.array(user_embedding, dtype=float)

    contrast_emb = -emb
    query_emb = [contrast_emb.tolist()]  # shape (1, dim)  # Negate for contrastive search

    # Query Chroma using internal ANN
    results = collection.query(
        query_embeddings=query_emb,
        n_results=max(50, query.top_k)  # retrieve more to filter type
    )

    # Optionally filter by type
    filtered = []
    for id_, doc, meta in zip(results['ids'], results['documents'], results['metadatas']):
        filtered.append({"id": id_, "document": doc})

    # Return top_k results
    return {"results": filtered[:query.top_k]}