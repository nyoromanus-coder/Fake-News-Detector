# 📰 Fake News Detection App

An NLP-based fake news detection system that classifies news articles as **real** or **fake** using machine learning. Built with Python, NLTK, and Flask.

## 📌 Overview

This app takes a news article or headline as input and predicts whether it is real or fake using a trained NLP classifier. It includes a clean Flask web interface for easy interaction.

## ✨ Features

- 🧠 **NLP-based Classification** — text preprocessing with NLTK
- 🌐 **Flask Web UI** — paste any article or headline for instant prediction
- 🔄 **Full ML Pipeline** — data preparation, preprocessing, and model training scripts
- 📊 **Clean Interface** — simple and intuitive design

## 🛠️ Tech Stack

- **Language:** Python
- **NLP:** NLTK, scikit-learn
- **Web Framework:** Flask
- **Frontend:** HTML/CSS

## 📁 Project Structure

```
Fake-News-Detector/
├── app.py              # Flask web application
├── prepare_data.py     # Data preparation script
├── preprocess.py       # Text preprocessing module
├── train_model.py      # Model training script
├── static/
│   └── style.css       # Stylesheet
└── templates/
    ├── index.html      # Main web UI
    └── style.css       # Template styles
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install flask nltk scikit-learn pandas numpy
```

### Download NLTK Data
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

### Run the App
```bash
python app.py
```
Open `http://localhost:5000` — paste any news article to check if it's fake.

### Train the Model
```bash
python prepare_data.py
python preprocess.py
python train_model.py
```

## 👨‍💻 Author

**Nyo Romanus (Nyochembeng)**  
BTech Cybersecurity — HIBMAT University Institute of Buea, Cameroon

## 📄 License

Academic project — feel free to learn from and build on it.
