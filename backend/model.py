import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


SONGS = pd.DataFrame([
    {"song_id": 1,  "title": "Blinding Lights",    "artist": "The Weeknd",     "genre": "pop",       "tempo": 171, "energy": 0.8, "valence": 0.6, "danceability": 0.51},
    {"song_id": 2,  "title": "Levitating",          "artist": "Dua Lipa",       "genre": "pop",       "tempo": 103, "energy": 0.7, "valence": 0.9, "danceability": 0.70},
    {"song_id": 3,  "title": "Stay",                "artist": "Kid LAROI",      "genre": "pop",       "tempo": 170, "energy": 0.6, "valence": 0.5, "danceability": 0.59},
    {"song_id": 4,  "title": "Peaches",             "artist": "Justin Bieber",  "genre": "r&b",       "tempo": 90,  "energy": 0.5, "valence": 0.8, "danceability": 0.68},
    {"song_id": 5,  "title": "Industry Baby",       "artist": "Lil Nas X",      "genre": "hip-hop",   "tempo": 149, "energy": 0.7, "valence": 0.6, "danceability": 0.73},
    {"song_id": 6,  "title": "Montero",             "artist": "Lil Nas X",      "genre": "hip-hop",   "tempo": 179, "energy": 0.6, "valence": 0.5, "danceability": 0.62},
    {"song_id": 7,  "title": "Good 4 U",            "artist": "Olivia Rodrigo", "genre": "pop-rock",  "tempo": 166, "energy": 0.8, "valence": 0.6, "danceability": 0.56},
    {"song_id": 8,  "title": "drivers license",     "artist": "Olivia Rodrigo", "genre": "pop",       "tempo": 72,  "energy": 0.4, "valence": 0.2, "danceability": 0.53},
    {"song_id": 9,  "title": "Happier Than Ever",   "artist": "Billie Eilish",  "genre": "pop",       "tempo": 60,  "energy": 0.3, "valence": 0.2, "danceability": 0.44},
    {"song_id": 10, "title": "bad guy",             "artist": "Billie Eilish",  "genre": "pop",       "tempo": 135, "energy": 0.6, "valence": 0.5, "danceability": 0.70},
    {"song_id": 11, "title": "Shape of You",        "artist": "Ed Sheeran",     "genre": "pop",       "tempo": 96,  "energy": 0.7, "valence": 0.9, "danceability": 0.83},
    {"song_id": 12, "title": "Watermelon Sugar",    "artist": "Harry Styles",   "genre": "pop",       "tempo": 95,  "energy": 0.8, "valence": 0.6, "danceability": 0.55},
    {"song_id": 13, "title": "Heat Waves",          "artist": "Glass Animals",  "genre": "indie-pop", "tempo": 80,  "energy": 0.6, "valence": 0.7, "danceability": 0.68},
    {"song_id": 14, "title": "Butter",              "artist": "BTS",            "genre": "k-pop",     "tempo": 110, "energy": 0.7, "valence": 0.8, "danceability": 0.87},
    {"song_id": 15, "title": "Permission to Dance", "artist": "BTS",            "genre": "k-pop",     "tempo": 124, "energy": 0.8, "valence": 0.9, "danceability": 0.80},
])


RATINGS = pd.DataFrame([
    [5, 4, 0, 0, 0, 0, 5, 3, 0, 4, 0, 0, 0, 0, 0],
    [4, 5, 3, 4, 0, 0, 0, 0, 0, 0, 5, 4, 0, 0, 0],
    [0, 0, 0, 0, 5, 4, 0, 0, 0, 5, 0, 0, 0, 0, 0],
    [0, 0, 4, 0, 0, 0, 5, 5, 4, 0, 0, 0, 3, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 5, 4, 0, 0, 5, 0, 0],
    [3, 4, 0, 5, 0, 0, 0, 0, 0, 0, 4, 5, 0, 4, 5],
    [0, 0, 0, 0, 4, 5, 0, 0, 0, 4, 0, 0, 0, 0, 0],
    [5, 0, 0, 0, 0, 0, 4, 0, 3, 5, 0, 3, 4, 0, 0],
],
    index=[f"user_{i}" for i in range(1, 9)],
    columns=[f"s{i}" for i in range(1, 16)]
)


def collaborative_filtering(user_id, top_n=5):
    matrix = RATINGS.copy().astype(float)
    sim = cosine_similarity(matrix)
    sim_df = pd.DataFrame(sim, index=matrix.index, columns=matrix.index)

    user_sim = sim_df[user_id].drop(user_id).sort_values(ascending=False)

    weighted = pd.Series(0.0, index=matrix.columns)
    sim_sum  = pd.Series(0.0, index=matrix.columns)

    for other, score in user_sim.items():
        if score <= 0:
            continue
        weighted += score * matrix.loc[other]
        sim_sum  += score * (matrix.loc[other] > 0).astype(float)

    predicted = (weighted / sim_sum.replace(0, np.nan)).fillna(0)
    heard = matrix.loc[user_id][matrix.loc[user_id] > 0].index
    predicted = predicted.drop(heard).sort_values(ascending=False).head(top_n)

    ids = [int(s[1:]) for s in predicted.index]
    result = SONGS[SONGS["song_id"].isin(ids)].copy()
    result["score"] = result["song_id"].map(dict(zip(ids, predicted.values))).round(2)
    return result[["title", "artist", "genre", "score"]].sort_values("score", ascending=False)


def content_based(song_title, top_n=5):
    features = ["tempo", "energy", "valence", "danceability"]
    scaler = MinMaxScaler()
    matrix = pd.DataFrame(
        scaler.fit_transform(SONGS[features]),
        index=SONGS["song_id"], columns=features
    )

    target = SONGS[SONGS["title"] == song_title]
    if target.empty:
        return pd.DataFrame()

    tid = target.iloc[0]["song_id"]
    sims = cosine_similarity(matrix.loc[tid].values.reshape(1, -1), matrix.values)[0]
    sim_series = pd.Series(sims, index=SONGS["song_id"]).drop(tid)
    top_ids = sim_series.sort_values(ascending=False).head(top_n).index

    result = SONGS[SONGS["song_id"].isin(top_ids)].copy()
    result["score"] = result["song_id"].map(sim_series.to_dict()).round(3)
    return result[["title", "artist", "genre", "score"]].sort_values("score", ascending=False)


def hybrid(user_id, top_n=5):
    cf = collaborative_filtering(user_id, top_n=10).rename(columns={"score": "cf"})
    cf["cf"] = cf["cf"] / cf["cf"].max()

    top_song_id = int(RATINGS.loc[user_id].idxmax()[1:])
    seed = SONGS[SONGS["song_id"] == top_song_id].iloc[0]["title"]

    cb = content_based(seed, top_n=10).rename(columns={"score": "cb"})

    merged = pd.merge(cf, cb, on=["title", "artist", "genre"], how="outer").fillna(0)
    merged["score"] = ((merged["cf"] + merged["cb"]) / 2).round(3)
    return merged[["title", "artist", "genre", "score"]].sort_values("score", ascending=False).head(top_n)