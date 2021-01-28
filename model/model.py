import pandas as pd
import numpy as np
import re
import nltk 
from nltk.tokenize import word_tokenize
from string import punctuation 
from nltk.corpus import stopwords 
from sklearn.model_selection import train_test_split

stopwords = set(stopwords.words('english') + list(punctuation))
all_words = []

def cleanData(tweet):
    tweet = tweet.lower() # convert text to lower-case
    tweet = re.sub('((www\.[^\s]+)|(https?://[^\s]+))', 'URL', tweet) # remove URLs
    tweet = re.sub('@[^\s]+', 'AT_USER', tweet) # remove usernames
    tweet = re.sub(r'#([^\s]+)', r'\1', tweet) # remove the # in #hashtag
    tweet = word_tokenize(tweet) # remove repeated characters (helloooooooo into hello)
    return [word for word in tweet if word not in stopwords]

df = pd.read_csv('data.csv')

df = df[['Tweet', 'Sentiment']]

df["Tweet"] = df["Tweet"].apply(lambda x: cleanData(x))

train, test = train_test_split(df, test_size=0.2)

for tweet in train['Tweet']:
    all_words.extend(tweet)

wordlist = nltk.FreqDist(all_words)
word_features = wordlist.keys()

def extract_features(tweet):
    tweet_words = set(tweet)
    features = {}
    for word in word_features:
        features['contains(%s)' % word] = (word in tweet_words)
    return features

trainingFeatures = nltk.classify.apply_features(extract_features, train.values.tolist())
NBayesClassifier = nltk.NaiveBayesClassifier.train(trainingFeatures)



NBResultLabels = [NBayesClassifier.classify(extract_features(tweet[0])) for tweet in test['Tweet'].to_list()]
# get the majority vote

print("Positive Sentiment Percentage = " + str(100*NBResultLabels.count('positive')/len(NBResultLabels)) + "%")
print("Negative Sentiment Percentage = " + str(100*NBResultLabels.count('negative')/len(NBResultLabels)) + "%")
print("Neutral Sentiment Percentage = " + str(100*NBResultLabels.count('neutral')/len(NBResultLabels)) + "%")
