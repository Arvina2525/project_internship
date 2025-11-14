"""
Robust Sentiment Analysis Script (handles EmptyDataError / empty files)
- Finds a non-empty CSV / Excel in current dir (ignores empty files)
- Tries multiple separators and encodings if needed
- Falls back to downloading from GitHub Task 4 raw folder (attempts several candidate names)
- Runs VADER sentiment analysis and produces plots + labeled CSV

Run in a Python env with:
pip install pandas matplotlib seaborn nltk wordcloud requests scikit-learn openpyxl
"""

import os
import re
import io
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# -------------------------
# Ensure nltk vader lexicon is present
# -------------------------
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    print("Downloading vader_lexicon...")
    nltk.download("vader_lexicon")

# -------------------------
# Helper: attempt to read a CSV with multiple separators/encodings
# -------------------------
def try_read_csv(path):
    # common separators and encodings
    seps = [',',';','\t','|']
    encodings = [None, 'utf-8', 'latin1', 'iso-8859-1']
    for enc in encodings:
        for sep in seps:
            try:
                # try with engine='python' to allow weird separators
                df = pd.read_csv(path, sep=sep, encoding=enc, engine='python', low_memory=False)
                # if dataframe has at least one column, accept
                if df.shape[1] >= 1 and df.shape[0] >= 1:
                    return df
            except pd.errors.EmptyDataError:
                # empty file; propagate by returning None
                return None
            except Exception:
                continue
    # final attempt: let pandas infer (no sep)
    try:
        df = pd.read_csv(path, low_memory=False)
        if df.shape[1] >= 1:
            return df
    except Exception:
        return None
    return None

def try_read_excel(path):
    try:
        df = pd.read_excel(path, engine='openpyxl')
        if df.shape[1] >= 1:
            return df
    except Exception:
        return None
    return None

# -------------------------
# Find candidate data files (CSV/XLSX) and skip empty/small ones
# -------------------------
files = os.listdir()
csv_files = [f for f in files if f.lower().endswith('.csv')]
xlsx_files = [f for f in files if f.lower().endswith(('.xlsx','.xls'))]

candidate_df = None
chosen_file = None

# prefer non-empty CSVs with likely names
def file_is_nonempty(path):
    try:
        return os.path.getsize(path) > 200  # byte threshold; adjust if needed
    except Exception:
        return False

# prefer files that look like "task4" or "social" etc
preferred_keywords = ("task", "task4", "social", "tweet", "tweets", "twitter", "comments", "reviews", "task_4")

# check CSVs
if csv_files:
    # try preferred named files first (non-empty)
    pref = [f for f in csv_files if any(k in f.lower() for k in preferred_keywords) and file_is_nonempty(f)]
    other = [f for f in csv_files if file_is_nonempty(f) and f not in pref]
    ordered = pref + other
    for f in ordered:
        print("Attempting to read CSV:", f)
        df_try = try_read_csv(f)
        if df_try is None:
            print("  -> Failed (empty or unreadable). Skipping.")
            continue
        candidate_df = df_try
        chosen_file = f
        break

# if no CSV loaded, try Excel
if candidate_df is None and xlsx_files:
    for f in xlsx_files:
        if not file_is_nonempty(f):
            continue
        print("Attempting to read Excel:", f)
        df_try = try_read_excel(f)
        if df_try is None:
            print("  -> Failed (unreadable). Skipping.")
            continue
        candidate_df = df_try
        chosen_file = f
        break

# -------------------------
# If still no dataset, attempt to download from GitHub Task 4 raw folder
# -------------------------
def try_download_github_task4():
    github_raw_base = "https://raw.githubusercontent.com/Prodigy-InfoTech/data-science-datasets/main/Task%204/"
    candidate_names = [
        "social_media_task4.csv",
        "task4.csv",
        "task_4.csv",
        "social_media.csv",
        "task4_dataset.csv",
        "dataset.csv",
        "Task4.csv",
        "Task 4.csv",
        "task-4.csv"
    ]
    for name in candidate_names:
        url = github_raw_base + name
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200 and len(r.content) > 200:
                try:
                    dfp = pd.read_csv(io.BytesIO(r.content), low_memory=False)
                    if dfp.shape[1] >= 1:
                        print(f"Downloaded and parsed {name} from GitHub raw.")
                        return dfp
                except Exception:
                    # try separators
                    for sep in [',',';','\t','|']:
                        try:
                            dfp = pd.read_csv(io.BytesIO(r.content), sep=sep, engine='python', low_memory=False)
                            if dfp.shape[1] >= 1:
                                print(f"Downloaded and parsed {name} from GitHub raw using sep='{sep}'.")
                                return dfp
                        except Exception:
                            continue
        except Exception:
            continue
    return None

if candidate_df is None:
    print("No readable local CSV/Excel found. Attempting to download from GitHub Task 4 folder...")
    candidate_df = try_download_github_task4()
    if candidate_df is not None:
        chosen_file = "downloaded_from_github_task4"
    else:
        # final helpful error with guidance
        raise FileNotFoundError(
            "No non-empty CSV/XLSX found in the working directory and download from GitHub failed.\n"
            "Please upload the dataset CSV/XLSX to the working directory and try again."
        )

# -------------------------
# We have a dataframe in candidate_df — proceed to sentiment analysis
# -------------------------
df = candidate_df.copy()
print("Loaded dataframe shape:", df.shape)
if chosen_file:
    print("Source file:", chosen_file)

# -------------------------
# Heuristics to detect text/date/topic columns
# -------------------------
text_column_candidates = ['text', 'tweet', 'content', 'message', 'review', 'post', 'comment', 'body']
date_column_candidates = ['date', 'created_at', 'timestamp', 'time', 'datetime']
topic_column_candidates = ['topic', 'brand', 'hashtag', 'category', 'subject']

columns_lower = [c.lower() for c in df.columns]

text_col = None
for cand in text_column_candidates:
    if cand in columns_lower:
        text_col = df.columns[columns_lower.index(cand)]
        break

if text_col is None:
    # fallback: pick first object column with long median length
    obj_cols = df.select_dtypes(include=['object']).columns.tolist()
    if obj_cols:
        lengths = {}
        for c in obj_cols:
            try:
                lengths[c] = df[c].astype(str).dropna().map(len).median()
            except Exception:
                lengths[c] = 0
        text_col = max(lengths, key=lengths.get)
        print(f"Falling back to column '{text_col}' as text column (largest median string length).")
    else:
        raise ValueError("No object/text columns detected in the dataset. Please provide a CSV with a text column.")

# date and topic detection
date_col = None
for cand in date_column_candidates:
    if cand in columns_lower:
        date_col = df.columns[columns_lower.index(cand)]
        break

topic_col = None
for cand in topic_column_candidates:
    if cand in columns_lower:
        topic_col = df.columns[columns_lower.index(cand)]
        break

print("Using text column:", text_col)
if date_col:
    print("Detected date column:", date_col)
if topic_col:
    print("Detected topic/brand column:", topic_col)

# -------------------------
# Text cleaning
# -------------------------
import re
def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r'http\S+|www\.\S+', '', s)  # remove urls
    s = re.sub(r'@\w+', '', s)               # remove mentions
    s = re.sub(r'#', '', s)                  # drop '#', keep word
    s = re.sub(r'[^a-z0-9\s]', ' ', s)       # keep alnum + spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

df['_clean_text'] = df[text_col].astype(str).map(clean_text)
df = df[df['_clean_text'].str.len() > 0].reset_index(drop=True)
print("After cleaning, rows with non-empty text:", df.shape[0])

# -------------------------
# Sentiment scoring with VADER
# -------------------------
sia = SentimentIntensityAnalyzer()

def vader_score(text):
    if not text:
        return {"neg":0.0,"neu":1.0,"pos":0.0,"compound":0.0}
    return sia.polarity_scores(text)

scores = df['_clean_text'].map(vader_score)
scores_df = pd.DataFrame(list(scores))
df = pd.concat([df.reset_index(drop=True), scores_df.reset_index(drop=True)], axis=1)

def label_from_compound(c):
    if c >= 0.05:
        return "positive"
    elif c <= -0.05:
        return "negative"
    else:
        return "neutral"

df['sentiment'] = df['compound'].map(label_from_compound)

# -------------------------
# Create output directories, save labeled data
# -------------------------
os.makedirs("plots", exist_ok=True)
os.makedirs("output", exist_ok=True)
out_csv = os.path.join("output", "sentiment_labeled.csv")
df.to_csv(out_csv, index=False)
print(f"Labeled dataset saved to: {out_csv}")

# -------------------------
# Visualizations
# -------------------------
sns.set(style="whitegrid")

# Sentiment distribution
plt.figure(figsize=(6,4))
order = ['positive','neutral','negative']
sns.countplot(x='sentiment', data=df, order=order)
plt.title("Sentiment Distribution (counts)")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("plots/sentiment_distribution_counts.png", dpi=150)
plt.show()

plt.figure(figsize=(6,4))
(df['sentiment'].value_counts(normalize=True).reindex(order) * 100).plot(kind='bar')
plt.title("Sentiment Distribution (%)")
plt.ylabel("Percent (%)")
plt.xlabel("Sentiment")
plt.tight_layout()
plt.savefig("plots/sentiment_distribution_percent.png", dpi=150)
plt.show()

# Sentiment over time (if date present)
if date_col:
    try:
        df['_date_parsed'] = pd.to_datetime(df[date_col], errors='coerce')
        df_time = df.dropna(subset=['_date_parsed']).copy()
        df_time['_date'] = df_time['_date_parsed'].dt.date
        daily = df_time.groupby(['_date','sentiment']).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
        daily_pct = daily.div(daily.sum(axis=1), axis=0) * 100
        plt.figure(figsize=(10,5))
        daily_pct.plot.area(figsize=(12,5))
        plt.title("Sentiment Share Over Time (daily %)")
        plt.ylabel("Percent (%)")
        plt.xlabel("Date")
        plt.legend(title="Sentiment")
        plt.tight_layout()
        plt.savefig("plots/sentiment_over_time_percent.png", dpi=150)
        plt.show()
    except Exception as e:
        print("Could not parse/plot date column:", e)

# Wordcloud
from wordcloud import WordCloud
all_text = " ".join(df['_clean_text'].tolist())
stopwords = set([w.lower() for w in ENGLISH_STOP_WORDS])
def filter_tokens(text):
    return " ".join([t for t in text.split() if len(t) > 2 and not t.isnumeric() and t not in stopwords])
wc = WordCloud(width=800, height=400, background_color='white', stopwords=stopwords, collocations=True).generate(filter_tokens(all_text))
plt.figure(figsize=(10,5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud (overall)")
plt.tight_layout()
plt.savefig("plots/wordcloud_overall.png", dpi=150)
plt.show()

# Top words by sentiment
from collections import Counter
def top_n_words(texts, n=20):
    tokens = []
    for t in texts:
        tokens += [tok for tok in t.split() if len(tok) > 2 and not tok.isnumeric() and tok not in stopwords]
    return Counter(tokens).most_common(n)

top_pos = top_n_words(df[df['sentiment']=='positive']['_clean_text'].tolist(), n=20)
top_neu = top_n_words(df[df['sentiment']=='neutral']['_clean_text'].tolist(), n=20)
top_neg = top_n_words(df[df['sentiment']=='negative']['_clean_text'].tolist(), n=20)

def plot_top_words(word_counts, title, fname):
    if not word_counts:
        return
    words, counts = zip(*word_counts)
    plt.figure(figsize=(8,4))
    sns.barplot(x=list(counts), y=list(words))
    plt.title(title)
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()

plot_top_words(top_pos, "Top words in Positive posts", "plots/top_words_positive.png")
plot_top_words(top_neu, "Top words in Neutral posts", "plots/top_words_neutral.png")
plot_top_words(top_neg, "Top words in Negative posts", "plots/top_words_negative.png")

# Sentiment by topic/brand (if topic_col exists)
if topic_col:
    top_topics = df[topic_col].value_counts().nlargest(8).index.tolist()
    df_topic = df[df[topic_col].isin(top_topics)]
    pivot = df_topic.pivot_table(index=topic_col, columns='sentiment', aggfunc='size', fill_value=0)[order]
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pivot_norm.plot(kind='bar', stacked=True, figsize=(10,5))
    plt.ylabel("Percent (%)")
    plt.title("Sentiment share by topic/brand (top topics)")
    plt.tight_layout()
    plt.savefig("plots/sentiment_by_topic.png", dpi=150)
    plt.show()

# Top positive/negative examples
def top_examples(df_in, sentiment_label, n=5):
    subset = df_in[df_in['sentiment']==sentiment_label].copy()
    subset = subset.sort_values(by='compound', ascending=False if sentiment_label=='positive' else True)
    cols = [text_col, '_clean_text', 'compound', 'pos', 'neu', 'neg']
    cols_exist = [c for c in cols if c in subset.columns]
    return subset[cols_exist].head(n)

print("\nTop positive examples:")
print(top_examples(df, 'positive', n=5).to_string(index=False))

print("\nTop negative examples:")
print(top_examples(df, 'negative', n=5).to_string(index=False))

print("\nDone. Labeled CSV saved to 'output/sentiment_labeled.csv'. Plots saved to 'plots/'")