import os
import pandas as pd
from textblob import TextBlob

df = pd.read_csv("tweets_trump.csv", lineterminator='\n')
print(df.head())
print(df.info())
df = df.drop(columns=['tweet_id', 'collected_at', 'user_description', 'source', 'user_followers_count'])
df = df.dropna()

subjectivity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
polarity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.polarity)
res_data = polarity_data.apply(lambda x: 'positive' if x > 0 else 'neutral' if x == 0 else 'negative')

df_trump = {
    'Tweet': df["tweet"], 'Subjectivity': subjectivity_data, 'Polarity': polarity_data, "Sentiment": res_data
}
res_trump = pd.DataFrame(df_trump)
print(res_trump.head())

df = pd.read_csv("tweets_biden.csv", lineterminator='\n')
print(df.head())
print(df.info())
df = df.drop(columns=['tweet_id', 'collected_at', 'user_description', 'source', 'user_followers_count'])
df = df.dropna()

subjectivity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
polarity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.polarity)
res_data = polarity_data.apply(lambda x: 'positive' if x > 0 else 'neutral' if x == 0 else 'negative')

df_biden = {
    'Tweet': df["tweet"], 'Subjectivity': subjectivity_data, 'Polarity': polarity_data, "Sentiment": res_data
}
res_biden = pd.DataFrame(df_biden)
print(res_biden.head())

print("Trump Sentiment :")
print(res_trump["Sentiment"].value_counts())

print("Biden Sentiment :")
print(res_biden["Sentiment"].value_counts())

##Extraction au format CSV
res_trump.merge(res_biden)
res_trump.to_csv('./model/data.csv')
