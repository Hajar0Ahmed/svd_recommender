import numpy as np
import pandas as pd
import random

from load_data import load_movielens
from svd import compute_svd, reconstruct,recommend_for_user

def main():
    print("Loading data...")
    R, ratings, movies = load_movielens()

    #1. Center ratings by user mean 
    print("Centering user ratings...")
    user_means = R.mean(axis=1)              # mean of each user's ratings
    R_centered = R.sub(user_means, axis=0)   # subtract user means
    R_svd_input = R_centered.fillna(0)       # fill missing values with 0

    # 2. Compute SVD
    print("Computing FULL SVD...")
    U, S, Vt = compute_svd(R_svd_input)

    # 3. Reconstruct matrices
    # Full reconstruction
    R_full = reconstruct(U, S, Vt)

    # use top k components
    k = 50
    R_k = reconstruct(U, S, Vt, k=k)

    # Add user means back for prediction
    R_pred = (R_k.T + user_means.values).T

    # ===== 4. Pick a random user and recommend movies =====
    user_id = random.choice(R.index)
    print(f"\nRandomly selected User ID: {user_id}")

    recs = recommend_for_user(R_pred, movies, R, user_id)

    print(f"\nTop Recommendations for User {user_id}:")
    print(recs)


if __name__ == "__main__":
    main()