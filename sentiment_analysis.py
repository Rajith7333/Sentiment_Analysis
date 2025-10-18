# sentiment_analysis.py
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Download stopwords
nltk.download('stopwords')
stop = set(stopwords.words('english'))

# --------------------------
# 1️⃣ Load Excel file
# --------------------------
# Use header=None if your Excel file has no proper header row
df = pd.read_excel("sentiment_data.xlsx", header=None)

# Assign proper column names based on your dataset
df.columns = ['id', 'topic', 'sentiment', 'text']

# Preview dataset
print("First 6 rows:\n", df.head(), "\n")

# --------------------------
# 2️⃣ Clean text
# --------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # Remove URLs
    text = re.sub(r"[^a-z\s]", "", text)        # Remove punctuation/numbers
    tokens = [w for w in text.split() if w not in stop]
    return " ".join(tokens)

df['clean_text'] = df['text'].apply(clean_text)

# --------------------------
# 3️⃣ Map sentiment labels to numbers
# --------------------------
label_map = {
    "Positive": 1,
    "Negative": 0,
    "Neutral": 2,
    "Irrelevant": 2
}

df['label'] = df['sentiment'].map(label_map)

# Check mapping
print("Label counts after mapping:\n", df['label'].value_counts(), "\n")

# --------------------------
# 4️⃣ Features and labels
# --------------------------
X = df['clean_text']   # input text
y = df['label']        # target numeric labels

# --------------------------
# 5️⃣ Vectorize text
# --------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# --------------------------
# 6️⃣ Split dataset
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------
# 7️⃣ Train model
# --------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# --------------------------
# 8️⃣ Evaluate model
# --------------------------
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

# --------------------------
# 9️⃣ Test with custom inputs
# --------------------------
samples = [
    "I loved the game, it was amazing!",
    "This was boring and terrible.",
    "I don't know what to say about it."
]

# Clean sample text
samples_clean = [clean_text(s) for s in samples]

# Predict
preds = model.predict(vectorizer.transform(samples_clean))

# Map numbers back to labels
label_names = {1: 'Positive', 0: 'Negative', 2: 'Neutral/Irrelevant'}

for s, p in zip(samples, preds):
    print(f"Text: {s}\n --> Predicted: {label_names[p]}\n")
