import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import LatentDirichletAllocation

class NLPPipeline:
    def __init__(self):
        # Brain part 1: Sentiment Classifier
        self.sentiment_vectorizer = TfidfVectorizer(max_features=5000)
        self.sentiment_model = LogisticRegression(max_iter=1000)
        
        # Brain part 2: Topic Finder
        self.topic_vectorizer = CountVectorizer(max_features=2000, stop_words='english')
        self.lda_model = LatentDirichletAllocation(n_components=5, random_state=42)

    def train_sentiment(self, X_train, y_train):
        X_tfidf = self.sentiment_vectorizer.fit_transform(X_train)
        self.sentiment_model.fit(X_tfidf, y_train)

    def train_topics(self, text_series):
        X_counts = self.topic_vectorizer.fit_transform(text_series)
        self.lda_model.fit(X_counts)

    def predict_sentiment(self, texts):
        X_tfidf = self.sentiment_vectorizer.transform(texts)
        return self.sentiment_model.predict(X_tfidf)

    def get_top_words_per_topic(self, n_top_words=7):
        words = self.topic_vectorizer.get_feature_names_out()
        topics = {}
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
            top_words = [words[i] for i in top_features_ind]
            topics[f"Topic #{topic_idx + 1}"] = top_words
        return topics

    def save_pipeline(self, filepath="nlp_pipeline.pkl"):
        joblib.dump(self, filepath)