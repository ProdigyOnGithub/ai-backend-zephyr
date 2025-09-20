from fastapi import FastAPI, HTTPException, Response, status, Depends, APIRouter
from .. import schemas
from typing import List, Optional
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
import torch


router = APIRouter(
    prefix="/senti-model",
    tags=['Sentiment-Model']
)

@router.get('/')
def call_model(data: schemas.ModelCall):
    label_cols = ['amusement', 'approval', 'caring', 'excitement', 'gratitude', 'joy', 'love', 'optimism', 'relief', 'surprise', 'Anxiety', 'Bipolar', 'Depression', 'Normal', 'Personality disorder', 'Stress', 'Suicidal']
    model_path = "./my_multilabel_sentiment_model"
    mood_scale = {
    'amusement': 1,
    'approval': 1,
    'caring': 1,
    'excitement': 1,
    'gratitude': 1,
    'joy': 1,
    'love': 1,
    'optimism': 1,
    'relief': 2,
    'surprise': 2,
    'Normal': 3,
    'Anxiety': 4,
    'Stress': 4,
    'Depression': 5,
    'Bipolar': 5,
    'Personality disorder': 5,
    'Suicidal': 5}

    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)


    inputs = tokenizer(data.text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.sigmoid(logits).numpy()[0]

    pred_index = probs.argmax()

    return {"status": label_cols[pred_index],
            "mood_scale": mood_scale[label_cols[pred_index]]}