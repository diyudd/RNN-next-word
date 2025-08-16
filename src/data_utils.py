import re
import emoji
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw_dataset.csv",encoding='latin1', header=None)
texts = df.iloc[:, 5]

def clean_text(text):
    text = text.lower()
    # ссылки
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    # упоминания
    text = re.sub(r'@\w+', '', text)
    # эмодзи
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'[^a-zа-яё0-9\s\.,!?;:\-\']', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

cleaned_texts = texts.apply(clean_text)
cleaned_df = pd.DataFrame({"text": cleaned_texts})
cleaned_df.to_csv("data/dataset_processed.csv", index=False)

# Выборки
train_texts, temp_texts = train_test_split(texts, test_size=0.2, random_state=42)
val_texts, test_texts = train_test_split(temp_texts, test_size=0.5, random_state=42)

train_df = pd.DataFrame({"text": train_texts})
val_df = pd.DataFrame({"text": val_texts})
test_df = pd.DataFrame({"text": test_texts})

train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

word_counts = [len(text.split()) for text in texts]

print("\nСтатистика по количеству слов в тексте:")
print(f"Среднее: {np.mean(word_counts):.2f}")
print(f"Медиана: {np.median(word_counts):.2f}")
print(f"5-й перцентиль: {np.percentile(word_counts, 5):.2f}")
print(f"95-й перцентиль: {np.percentile(word_counts, 95):.2f}")

plt.hist(word_counts, bins=50, edgecolor='black')
plt.title("Распределение количества слов в текстах")
plt.xlabel("Количество слов")
plt.ylabel("Частота")
plt.grid(True)
plt.show() 