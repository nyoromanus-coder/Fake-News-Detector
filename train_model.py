import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import linearSVC
model = linearSVC()
import pickle
from preprocess import clean_text

# Load dataset
data = pd.read_csv("data/news.csv")

# Clean text
data['text'] = data['text'].apply(clean_text)

# Features and labels
X = data['text']
y = data['label']

# Convert text to numbers
vectorizer = TfidfVectorizer(max_df=0.7, ngram_range=(1,2),min_df=5)
X = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("Model trained successfully!")
print("Training accuracy:", model.score(X_train, y_train))
print("Testing accuracy:", model.score(X_test, y_test))