import pandas as pd
import os

def load_movielens(path="data/ml-100k"):
    ratings = pd.read_csv(
        os.path.join(path, "u.data"),
        sep="\t",
        names=["userID", "movieID", "rating", "timestamp"]
    )

    movies = pd.read_csv(
        os.path.join(path, "u.item"),
        sep="|",
        encoding="ISO-8859-1",
        header=None,
        names=["movieID", "title", "release_date", "video_release", "IMDb_URL",
               "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
               "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
               "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
    )[["movieID", "title"]]

    # Build rating matrix
    R = ratings.pivot_table(index="userID", columns="movieID", values="rating")

    return R, ratings, movies