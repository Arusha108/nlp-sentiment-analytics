import re
import spacy

# Load the language model
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()  # Make lowercase
    text = re.sub(r'<.*?>', '', text)  # Remove HTML
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove numbers/punctuation
    
    # Tokenize and remove stop words (like 'the', 'is', 'and')
    doc = nlp(text)
    cleaned = [token.lemma_ for token in doc if not token.is_stop and not token.is_space]
    return " ".join(cleaned)