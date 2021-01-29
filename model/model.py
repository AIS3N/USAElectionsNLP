from os import read
import pandas as pd
import numpy as np
import re
import nltk 
import csv
from nltk.tokenize import word_tokenize
from string import punctuation 
from nltk.corpus import stopwords 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


filename = 'data_extract.csv'

tweets = []
sentiments = []
all_words = []

stopwords = set(stopwords.words('english') + list(punctuation))
def cleanData(tweet):
    tweet = tweet.lower() # convert text to lower-case
    tweet = re.sub('((www\.[^\s]+)|(https?://[^\s]+))', 'URL', tweet) # remove URLs
    tweet = re.sub('@[^\s]+', 'AT_USER', tweet) # remove usernames
    tweet = re.sub(r'#([^\s]+)', r'\1', tweet) # remove the # in #hashtag
    tweet = word_tokenize(tweet) # remove repeated characters (helloooooooo into hello)
    return [word for word in tweet if word not in stopwords]

with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            tweets.append((cleanData(row[0]), row[1]))

tweets_train, tweets_test = train_test_split(tweets, test_size=0.3)

for (text,sentiments) in tweets_train:
    all_words.extend(text)

wordlist = nltk.FreqDist(all_words)
word_features = wordlist.keys()

def extract_features(tweet):
    tweet_words = set(tweet)
    features = {}
    for word in word_features:
        features['contains(%s)' % word] = (word in tweet_words)
    return features

trainingFeatures = nltk.classify.apply_features(extract_features, tweets_train)
NBayesClassifier = nltk.NaiveBayesClassifier.train(trainingFeatures)

NBayesClassifier.show_most_informative_features()

NBResultLabels = [NBayesClassifier.classify(extract_features(tweet[0])) for tweet in tweets_test]
testLabel = [tweet[1] for tweet in tweets_test]

print(accuracy_score(testLabel, NBResultLabels))