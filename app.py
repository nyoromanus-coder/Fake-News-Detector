from flask import Flask, render_template, request
import pickle
import requests
from bs4 import BeautifulSoup
from preprocess import clean_text

app = Flask(__name__)

# Load model
model = pickle.load(open('model/model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))


# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Predict from text
@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['news']

    if not text.strip():
        return render_template("index.html", prediction_text="Please enter some text.")

    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]
    confidence = max(probability) * 100

    result = "Fake News" if prediction == 0 else "Real News"

    return render_template(
        "index.html",
        prediction_text=f"{result} ({confidence:.2f}% confidence)"
    )


# Extract text from URL
def extract_text_from_url(url):
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')

        paragraphs = soup.find_all('p')
        text = " ".join([p.get_text() for p in paragraphs])

        return text
    except:
        return None


# Predict from URL
@app.route('/predict_url', methods=['POST'])
def predict_url():
    url = request.form['url']

    article = extract_text_from_url(url)

    if not article:
        return render_template("index.html", prediction_text="Could not extract text from URL.")

    cleaned = clean_text(article)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]
    confidence = max(probability) * 100

    result = "Fake News" if prediction == 0 else "Real News"

    return render_template(
        "index.html",
        prediction_text=f"{result} ({confidence:.2f}% confidence)"
    )


if __name__== "__main__":
    app.run(debug=True)