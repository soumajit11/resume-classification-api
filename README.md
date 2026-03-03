# Resume Screening & Job Classification API

An end-to-end NLP-based Resume Classification system built using TF-IDF and Logistic Regression, deployed as a REST API using Flask.

## 🚀 Features

- Text preprocessing pipeline (cleaning, stopword removal)
- TF-IDF feature extraction
- Logistic Regression classification
- Model evaluation with accuracy and classification report
- REST API for real-time predictions
- Clean project structure with virtual environment and requirements.txt

## 🛠 Tech Stack

- Python
- Pandas
- Scikit-learn
- NLTK
- Flask
- Git

## 📂 Project Structure

```
resume-classification-api/
│
├── data/
├── model/
├── app.py
├── train.py
├── preprocess.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ How to Run

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Train model

```bash
python train.py
```

### 3️⃣ Run API

```bash
python app.py
```

API runs at:

```
http://127.0.0.1:5000/
```

## 📡 API Endpoint

**POST** `/predict`

Example request:

```json
{
  "resume_text": "Experienced Python developer skilled in machine learning and data analysis."
}
```

Example response:

```json
{
  "predicted_category": "Data Science"
}
```

## 📊 Model Performance

- Accuracy: ~99%
- Evaluated using precision, recall, and F1-score

---

Built as a portfolio project to demonstrate NLP, Machine Learning, and API deployment skills.

Note: High accuracy is due to structured dataset. Real-world resumes would require larger datasets and advanced NLP techniques.
