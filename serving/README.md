# Model Serving

This directory contains the components required to deploy and run the customer churn prediction model.

## Files

- `app.py` – FastAPI application for real-time churn predictions.
- `predict_batch.py` – Script for batch customer churn predictions.
- `requirements.txt` – Python dependencies required to run the application.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt

uvicorn app:app --reload


2. Click **Commit changes**.

### Next

We'll upload the three actual files into this same `serving` folder:

- `app.py`
- `predict_batch.py`
- `requirements.txt`

You're doing this correctly. One step at a time!
