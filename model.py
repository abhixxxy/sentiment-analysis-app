import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

class SentimentModel:
    def __init__(self):
        self.model = None

    def train(self, texts, labels):
        # Create a pipeline that vectorizes text then applies Naive Bayes
        self.model = make_pipeline(TfidfVectorizer(), MultinomialNB())
        self.model.fit(texts, labels)
        print("Model trained successfully.")

    def predict(self, text):
        if not self.model:
            raise Exception("Model not trained yet!")
        
        prediction = self.model.predict([text])[0]
        # Mock probabilities for demo
        proba = self.model.predict_proba([text])[0]
        
        return {
            "sentiment": prediction,
            "confidence": max(proba)
        }

    def save_model(self, path="sentiment_model.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
