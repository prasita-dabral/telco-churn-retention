from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class KMeansSegmenter(BaseEstimator, TransformerMixin):

    def __init__(self, n_clusters=4, seg_features=None):
        self.n_clusters   = n_clusters
        self.seg_features = seg_features

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler()
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10
        )
        X_seg = self.scaler_.fit_transform(X[self.seg_features])
        self.kmeans_.fit(X_seg)
        return self

    def transform(self, X, y=None):
        X        = X.copy()
        X_seg    = self.scaler_.transform(X[self.seg_features])
        X["cluster"] = self.kmeans_.predict(X_seg)
        return X