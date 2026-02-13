import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

df = pd.read_csv("twitter_training.csv", header=None)

df.columns = ['ID', 'Topic', 'Sentiment', 'Tweet']

df.head()

df.info()

df.shape

df.isnull().sum()

df.dropna(inplace=True)

df['Sentiment'].value_counts()

def clean_text(text):
    text = text.lower()                      # lowercase
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"@\w+", "", text)         # remove mentions
    text = re.sub(r"#\w+", "", text)         # remove hashtags
    text = re.sub(r"[^a-z\s]", "", text)     # remove punctuation & numbers
    return text

df['Clean_Tweet'] = df['Tweet'].apply(clean_text)

sns.countplot(x='Sentiment', data=df)
plt.title("Sentiment Distribution")
plt.show()

top_topics = df['Topic'].value_counts().head(5).index
df_top = df[df['Topic'].isin(top_topics)]

sns.countplot(x='Topic', hue='Sentiment', data=df_top)
plt.xticks(rotation=45)
plt.title("Sentiment by Top Topics")
plt.show()

df['Sentiment_Num'] = df['Sentiment'].replace({
    'Negative': 0,
    'Neutral': 1,
    'Positive': 2
})

from collections import Counter

all_words = ' '.join(df['Clean_Tweet']).split()
word_freq = Counter(all_words)

word_freq.most_common(10)

common_words = word_freq.most_common(10)
words = [word[0] for word in common_words]
counts = [word[1] for word in common_words]

plt.bar(words, counts)
plt.title("Most Common Words in Tweets")
plt.xticks(rotation=45)
plt.show()


