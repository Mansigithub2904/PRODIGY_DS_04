import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load data
df = pd.read_csv("../data/sentiment_data.csv")

# Sentiment Distribution
sns.countplot(x='sentiment', data=df)
plt.title("Sentiment Distribution")
plt.savefig("../outputs/plots/sentiment_distribution.png")
plt.clf()

# Word Cloud
text = " ".join(df['text'].astype(str))
wordcloud = WordCloud(width=800, height=400).generate(text)

plt.imshow(wordcloud)
plt.axis('off')
plt.savefig("../outputs/plots/wordcloud.png")