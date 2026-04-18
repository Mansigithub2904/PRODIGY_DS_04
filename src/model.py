import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import clean_text

# Load dataset
df = pd.read_csv("../data/sentiments_data.csv", header=None)
df.columns = ['id', 'topic', 'sentiment', 'text']
print(df.head()) 

# Handle missing values
df['text'] = df['text'].fillna("")

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

# Clean text
df['clean_text'] = df['text'].astype(str).apply(clean_text)

# Features & labels
X = df['clean_text']
y = df['sentiment']

# Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save artifacts
joblib.dump(model, "../outputs/model.pkl")
joblib.dump(vectorizer, "../outputs/vectorizer.pkl")

print("✅ Model & Vectorizer saved successfully")