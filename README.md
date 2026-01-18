# Sentiment Analysis Web App

A Machine Learning powered web application that analyzes text (reviews, tweets, feedback) to determine sentiment polarity (Positive, Negative, Neutral).

## 🧠 Features
- **Real-time Analysis**: Instant sentiment prediction API.
- **Visualizations**: Confidence score graphs.
- **History**: Logs of recent analyses.

## 🛠️ Tech Stack
- **Python**: Core logic.
- **Scikit-learn**: Model training (Logistic Regression / Naive Bayes).
- **FastAPI**: High-performance API framework.
- **Pandas/Numpy**: Data processing.

## 🧬 Model Pipeline
The project uses a `TfidfVectorizer` converting text to vectors, fed into a `MultinomialNB` classifier trained on the IMDb movie reviews dataset.

## 📂 Usage
```bash
# Install dependencies
pip install -r requirements.txt

# Run API
uvicorn app:app --reload
```
