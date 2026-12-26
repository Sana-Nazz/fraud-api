# Fraud Scoring API

Scores a card transaction and returns a fraud probability and a label.

## Run it

    pip install -r requirements.txt

Put creditcard.csv (Kaggle: mlg-ulb/creditcardfraud) in data/, then:

    python -m src.train
    uvicorn app.main:app

Open http://127.0.0.1:8000/docs. With the server running: python tests/test_api.py

## Settings

Edit config.json, or set the FRAUD_THRESHOLD environment variable. Restart the server after changes.

## Security

Never load a model file from a source you do not trust.
Project goal: flag risky transactions.
