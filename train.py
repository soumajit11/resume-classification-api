import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from preprocess import clean_text

# Load dataset
data = pd.read_csv("data/UpdatedResumeDataSet.csv")

# Clean text
data['cleaned_resume'] = data['Resume'].apply(clean_text)

# Features and labels
X = data['cleaned_resume']
y = data['Category']

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=5000)
X_vectorized = tfidf.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
scores = cross_val_score(model, X_vectorized, y, cv=5)
print("Cross-validation accuracy:", scores.mean())

# Save model and vectorizer
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("\nModel and vectorizer saved successfully!")