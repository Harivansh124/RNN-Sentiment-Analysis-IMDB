# 🎬 Sentiment Analysis on IMDB Reviews using RNN (NLP)

An end-to-end Natural Language Processing project that classifies movie reviews as **positive** or **negative** using a Recurrent Neural Network (RNN) built from scratch in **PyTorch**.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-informational)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-85.70%25-success)

## 📖 Overview

This project implements a complete NLP pipeline — from raw, noisy review text to a trained deep learning classifier:

**Text Cleaning → Stopword Removal → Stemming → TF-IDF Vectorization → RNN → Sentiment Prediction**

The model is trained on the **IMDB Dataset of 50,000 Movie Reviews**, a balanced benchmark dataset widely used for binary sentiment classification.

## 🧠 Approach

| Stage | Technique |
|---|---|
| Text preprocessing | Lowercasing, URL removal, punctuation removal, HTML tag stripping |
| Tokenization | NLTK `word_tokenize` |
| Stopword removal | NLTK English stopword list |
| Stemming | Porter Stemmer |
| Feature extraction | TF-IDF Vectorization (top 5,000 features) |
| Model | Single-layer RNN (hidden size 128) + Fully Connected output layer, PyTorch |
| Loss / Optimizer | Binary Cross-Entropy Loss, Adam |

## 📊 Results

- Trained for **10 epochs** on an 80/20 train-test split
- **Test Accuracy: 85.70%**

## 🗂️ Project Structure

```
RNN-Sentiment-Analysis-IMDB/
├── RNN_Sentiment_Analysis.ipynb   # Main notebook (EDA → preprocessing → model → training → evaluation)
├── requirements.txt               # Python dependencies
├── README.md
└── LICENSE
```

## 📦 Dataset

This project uses the **[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)** (Kaggle).

The dataset file is not included in this repository due to its size. To run the notebook:
1. Download `IMDB Dataset.csv` from the link above
2. Rename it to `IMDB_Dataset.csv`
3. Place it in the same folder as the notebook

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/Harivansh124/RNN-Sentiment-Analysis-IMDB.git
cd RNN-Sentiment-Analysis-IMDB

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook RNN_Sentiment_Analysis.ipynb
```

## 🛠️ Tech Stack

`Python` · `PyTorch` · `Pandas` · `NLTK` · `Scikit-learn` · `Jupyter Notebook`

## 👤 Author

**Harivansh Agrawal**
Aspiring AI/ML Engineer | Deep Learning & GenAI / Prompt Engineering

[GitHub](https://github.com/Harivansh124) · [LinkedIn](https://linkedin.com/in/harivansh-agrawal)

---
⭐ If you found this project useful, consider giving it a star!
