import os
import pandas as pd
from textblob import TextBlob
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import geopandas as gpd
from shapely.geometry import Point

df = pd.read_csv("tweets_trump.csv", lineterminator='\n')
print(df.head())
print(df.info())
df = df.drop(columns=['tweet_id', 'collected_at', 'user_description', 'source', 'user_followers_count'])
df = df.dropna()
df_na = df.copy()
df_na = df_na.loc[df_na['continent'] == "North America"]

subjectivity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
polarity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.polarity)
res_data = polarity_data.apply(lambda x: 'positive' if x > 0 else 'neutral' if x == 0 else 'negative')

df_trump = {
    'Tweet': "'" + df["tweet"] + "'", "lat": df["lat"], "long": df["long"],'Subjectivity': subjectivity_data, 'Polarity': polarity_data, "Sentiment": res_data
}
res_trump = pd.DataFrame(df_trump)
print("Trump Dataframe")
print(res_trump.head())

df_trump_na = {
    'Tweet': "'" + df_na["tweet"] + "'", "lat": df_na["lat"], "long": df_na["long"],'Subjectivity': subjectivity_data, 'Polarity': polarity_data, "Sentiment": res_data
}
res_trump_na = pd.DataFrame(df_trump_na)
res_trump_na = res_trump_na.dropna()
print("Trump NA Dataframe")
print(res_trump_na.head())

df = pd.read_csv("tweets_biden.csv", lineterminator='\n')
print(df.head())
print(df.info())
df = df.drop(columns=['tweet_id', 'collected_at', 'user_description', 'source', 'user_followers_count'])
df = df.dropna()

subjectivity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
polarity_data = df["tweet"].apply(lambda x: TextBlob(x).sentiment.polarity)
res_data = polarity_data.apply(lambda x: 'positive' if x > 0 else 'neutral' if x == 0 else 'negative')

df_biden = {
    'Tweet': df["tweet"], "lat": df["lat"], "long": df["long"], 'Subjectivity': subjectivity_data, 'Polarity': polarity_data, "Sentiment": res_data
}
res_biden = pd.DataFrame(df_biden)
print(res_biden.head())

print("Trump Sentiment :")
trump_stats = res_trump["Sentiment"].value_counts()
print(trump_stats)

print("Biden Sentiment :")
biden_stats = res_biden["Sentiment"].value_counts()
print(biden_stats)
print("-----------------")
print(biden_stats["positive"])

# Histogram / Comparaison Trump et Biden

histo = {
    "Trump": [trump_stats["positive"], trump_stats["negative"], trump_stats["neutral"]],
    "Biden": [biden_stats["positive"], biden_stats["negative"], biden_stats["neutral"]]
}
df_histo = pd.DataFrame(histo, index=["Positive", "Negative", "Neutral"])
print(df_histo.head())
img = df_histo.plot(kind="bar").get_figure()
img.savefig("img.png")

# Cartographie Trump
m = gpd.read_file('./shapes/99bfd9e7-bb42-4728-87b5-07f8c8ac631c2020328-1-1vef4ev.lu5nk.shp')
fig, ax = plt.subplots(figsize = (15,15))
m.plot(ax = ax)
geometry = [Point(xy) for xy in zip(res_trump["long"], res_trump["lat"])]
geometry[:3]
geo_df = gpd.GeoDataFrame(res_trump, crs={"init": "epsg:4326"}, geometry=geometry)
print(geo_df.head())
geo_df[geo_df["Sentiment"] == "negative"].plot(ax = ax, markersize=10, marker="o", color="red", label="Negative", alpha=0.5)
geo_df[geo_df["Sentiment"] == "positive"].plot(ax = ax, markersize=10, marker="^", color="green", label="Positive", alpha=0.5)
# geo_df[geo_df["Sentiment"] == "neutral"].plot(ax = ax, markersize=5, color="grey", label="Neutral")
plt.title("Cartographie Trump")
plt.legend(prop={"size": 10})
plt.savefig("map_trump.png")

# Cartographie Biden
m = gpd.read_file('./shapes/99bfd9e7-bb42-4728-87b5-07f8c8ac631c2020328-1-1vef4ev.lu5nk.shp')
fig, ax = plt.subplots(figsize = (15,15))
m.plot(ax = ax)
geometry = [Point(xy) for xy in zip(res_biden["long"], res_biden["lat"])]
geometry[:3]
geo_df = gpd.GeoDataFrame(res_biden, crs={"init": "epsg:4326"}, geometry=geometry)
print(geo_df.head())
geo_df[geo_df["Sentiment"] == "negative"].plot(ax = ax, markersize=10, marker="o", color="red", label="Negative", alpha=0.5)
geo_df[geo_df["Sentiment"] == "positive"].plot(ax = ax, markersize=10, marker="^", color="green", label="Positive", alpha=0.5)
# geo_df[geo_df["Sentiment"] == "neutral"].plot(ax = ax, markersize=5, color="grey", label="Neutral")
plt.title("Cartographie Biden")
plt.legend(prop={"size": 10})
plt.savefig("map_biden.png")

# Extraction au format CSV
res_trump.merge(res_biden)
res_trump.to_csv('./model/data.csv', quotechar="'")

# Extraction au format CSV
res_trump_na.to_csv('./model/data_trump_na.csv', quotechar="'")
