import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('sentiment.txt', sep = ';', names = ['text','label'])

print(df.head())
print(df["label"].value_counts(normalize=True))

import re
# re.sub(r"http\S+|www\S+", "", text)        # URLs
# re.sub(r"<.*?>", "", text)                # HTML
# re.sub(r"\d+", "", text)                  # Numbers
# re.sub(r"[^\w\s]", "", text)              # Punctuation
# re.sub(r"\s+", " ", text).strip()          # Whitespace

def clean_text(text: str) -> str:
    text = text.lower()

    # remove template leakage
    text = re.sub(r"\b(i feel|i am feeling|im feeling|i was feeling)\b", "", text)

    # remove urls
    text = re.sub(r"http\S+|www\S+", "", text)

    # keep only letters
    text = re.sub(r"[^a-z\s]", " ", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


from sklearn.model_selection import train_test_split

X = df["text"].apply(clean_text)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.9,
    sublinear_tf=True,
    # stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_vec, y_train)

from sklearn.metrics import classification_report, accuracy_score

y_pred = model.predict(X_test_vec)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

sample_text = "I am feeling absolutely devastated."

# clean text
sample_text_clean = clean_text(sample_text)

# vectorize (DO NOT fit again)
sample_vec = vectorizer.transform([sample_text_clean])

# predict
prediction = model.predict(sample_vec)
print(prediction)