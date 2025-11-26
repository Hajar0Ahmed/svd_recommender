import numpy as np
from scipy.linalg import svd
import pandas as pd

def compute_svd(A):
    """
    Compute SVD via symmetric eigendecomposition
    Works for m >= n. 
    Returns U (m×n), S (n,), Vt (n×n)
    """
    m, n = A.shape

    # A^T A is symmetric positive semi-definite
    ATA = A.T @ A

    # eigen decomposition (symmetric!)
    eigenvalues, V = np.linalg.eigh(ATA)

    # sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    V = V[:, idx]

    # singular values
    S = np.sqrt(np.clip(eigenvalues, 0, None))

    # compute U
    U = np.zeros((m, n))
    for i in range(n):
        if S[i] > 1e-10:
            U[:, i] = (A @ V[:, i]) / S[i]

    return U, S, V.T


def reconstruct(U, S, Vt, k=None):
    """
    Reconstruct matrix using full or truncated SVD.

    If k=None:
        Use the full SVD reconstruction U Σ Vᵀ
    Else:
        Use rank–k approximation (top k components)

    Returns
    -------
    M_hat : np.ndarray
    """
    if k is None:
        Sigma = np.zeros((U.shape[1], Vt.shape[0]))
        np.fill_diagonal(Sigma, S)
        return U @ Sigma @ Vt

    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    Vt_k = Vt[:k, :]
    return U_k @ S_k @ Vt_k


def recommend_for_user(R_pred, movies, R, user_id, top_n=10):
    """
    Recommend top-N movies for a user based on predicted ratings.

    Parameters
    ----------
    R_pred : np.ndarray
        SVD reconstructed matrix (predicted ratings)
    movies : pd.DataFrame
        Movie metadata
    R : pd.DataFrame
        Original rating matrix
    user_id : int
        1-indexed MovieLens user ID
    top_n : int
        Number of recommendations

    Returns
    -------
    DataFrame sorted by predicted rating desc
    """
    user_row = user_id - 1

    preds = pd.Series(R_pred[user_row], index=R.columns)

    # Remove movies the user already rated
    already = R.iloc[user_row].dropna().index
    preds = preds.drop(already, errors="ignore")

    top_ids = preds.nlargest(top_n).index

    recs = movies[movies["movieID"].isin(top_ids)].copy()
    recs["predicted_rating"] = preds.loc[top_ids].values
    return recs.sort_values("predicted_rating", ascending=False)