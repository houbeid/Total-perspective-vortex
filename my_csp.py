from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
from scipy.linalg import eigh

class MyCSP(BaseEstimator, TransformerMixin):

    def __init__(self, n_components=4):
        self.n_components = n_components

    def covariance(self, epoch: np.ndarray) -> np.ndarray:
        C = epoch @ epoch.T
        C = C / np.trace(C)
        return C

    def fit(self, X, y):
        """
        X: shape (n_trials, n_channels, n_times)
        y: labels 0 ou 1
        """
        #1️ Séparer les classes
        X1 = X[y == 0]
        X2 = X[y == 1]

        #2️ Calculer covariance moyenne par classe
        C1 = np.mean([self.covariance(E) for E in X1], axis=0)
        C2 = np.mean([self.covariance(E) for E in X2], axis=0)

        #3️ Eigenvalue problem
        eigvals, eigvecs = eigh(C1, C1 + C2)

        #4️ Sélection des filtres CSP (extrêmes)
        W = np.column_stack([eigvecs[:, 0], eigvecs[:, -1]])

        #5️ Stocker les filtres pour transformer plus tard
        self.filters_ = W
        return self


    def transform(self, X):

        if not hasattr(self, "filters_"):
            raise ValueError("Les filtres CSP n'ont pas été appris. Faites fit() avant transform().")
        
        W = self.filters_  # n_channels × n_components
        features = []

        # Pour chaque epoch
        for E in X:
            Z = W.T @ E                  # components CSP (n_components × n_times)
            feat = np.log(np.var(Z, axis=1))  # log-variance pour chaque component
            features.append(feat)
        
        features = np.array(features)   # n_trials × n_components
        return features
