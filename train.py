import pandas as pd
from sklearn.model_selection import train_test_split
from src.text_processor import clean_text
from src.model import NLPPipeline

print("🔄 Step 1: Loading Dataset...")
df = pd.read_csv("data/reviews.csv")
df = df.dropna(subset=['Review Text'])

# Take a small sample to make processing fast
df = df.sample(n=min(1000, len(df)), random_state=42)

print("🔄 Step 2: Cleaning text data...")
df['cleaned_text'] = df['Review Text'].apply(clean_text)

print("🔄 Step 3: Mapping ratings to sentiment...")
# Ratings 4-5 stars = Positive (1), 1-3 stars = Negative (0)
df['sentiment'] = df['Rating'].apply(lambda x: 1 if x >= 4 else 0)

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], df['sentiment'], test_size=0.2, random_state=42
)

print("🔄 Step 4: Training Models...")
pipeline = NLPPipeline()
pipeline.train_sentiment(X_train, y_train)
pipeline.train_topics(df['cleaned_text'])

print("🔄 Step 5: Saving trained model...")
pipeline.save_pipeline()
print("🎉 Success! Saved as 'nlp_pipeline.pkl'.")