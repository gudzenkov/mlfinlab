"""
Implementation of historically weighted regression method based on relevance.
"""
# pylint: disable=invalid-name

import warnings
from typing import Tuple
import numpy as np


class HistoryWeightRegression:
    """
    The class that houses all related methods for the historically weighted regression tool.
    """

    def __init__(self, Y_train: np.array, X_train: np.array, check_condi_num: bool = False):
        """
        Instantiate the class with data.

        :param Y_train: (np.array) The 1D (n, ) dependent data vector.
        :param X_train:  (np.array) The 2D (n-by-k) independent data vector, n: num of instances, k: num of variables
            or features.
        :param check_condi_num: (bool) Optional. Whether to check the condition number of the covariance matrix and
            fisher info matrix from the training data X (Their values are the same). If this number is too large then it
            may lead to numerical issues. Defaults to False. Toggle this off to save some computing time.
        """
        self.Y_train = Y_train
        self.X_train = X_train
        # Aliases for backward compatibility with notebook examples
        self.X = X_train
        self.Y = Y_train

        self.n = X_train.shape[0]
        self.k = X_train.shape[1]

        # Calculate training data statistics
        self.X_avg = np.mean(X_train, axis=0)
        self.Y_avg = np.mean(Y_train)

        # Center the training data
        X_centered = X_train - self.X_avg

        # Calculate covariance and fisher info matrices
        self.cov_mtx, self.fisher_info_mtx = self._calc_cov_and_fisher(X_centered, check_condi_num)

    def get_fit_result(self) -> dict:
        """
        Fit result and statistics using the training data.

        :return: (dict) The fit result and associated statistics.
        """
        return {
            'n_samples': self.n,
            'n_features': self.k,
            'X_mean': self.X_avg,
            'Y_mean': self.Y_avg,
            'covariance_matrix': self.cov_mtx,
            'fisher_info_matrix': self.fisher_info_mtx,
            'condition_number': np.linalg.cond(self.cov_mtx)
        }

    def predict(self, X_t: np.array, relev_ratio_threshold: float = 1) -> np.array:
        """
        Predict the result using fitted model from a subsample chosen by the ratio of relevance.

        For example, if relev_ratio_threshold = 0.4, then it chooses the top 40 percentile data ranked by relevance to
        x_t. This method returns the prediction in column 0, also returns the associated prediction standard
        deviations in the column 1.

        For each row element x_t in X_t we have the following:
        y_t := y_avg + 1/(n-1) * sum{relevance(x_i, x_t) * (y_i - y_avg), subsample}
        where y_i, x_i are from subsamples. The matrix form is:
        y_t := y_avg + 1/(n-1) * (x_t - x_avg).T @ fisher_info_mtx @ (X_sub - x_avg).T @ (y_sub - y_avg)

        :param X_t: (np.array) The 2D (n_t-by-k) test data, n_t is the number of instances, k is the number of
            variables or features.
        :param relev_ratio_threshold: (float) Optional. The subsample ratio to use for predicting values ranked by
            relevance, must be a number between [0, 1]. For example, 0.6 corresponds to the top 60 percentile data
            ranked by relevance to x_t. Defaults to 1.
        :return: (np.array) The predicted results in col 0, and standard deviations in col 1.
        """
        # Handle 1D input
        if len(X_t.shape) == 1:
            X_t = X_t.reshape(1, -1)

        n_t = X_t.shape[0]
        results = np.zeros((n_t, 2))

        # Predict for each test instance
        for i in range(n_t):
            pred, std = self.predict_one_val(X_t[i], relev_ratio_threshold)
            results[i, 0] = pred
            results[i, 1] = std

        return results

    def predict_one_val(self, x_t: np.array, relev_ratio_threshold: float = 1) -> Tuple[float, float]:
        """
        Predict one value using fitted model from a subsample chosen by the ratio of relevance.

        For example, if relev_ratio_threshold = 0.4, then it chooses the top 40 percentile data ranked by relevance to
        x_t. This method also returns the associated prediction standard deviations.

        y_t := y_avg_sub + 1/(n-1) * sum{relevance(x_i, x_t) * (y_i - y_avg_sub), subsample}
        where y_i, x_i are from subsamples. The equivalent matrix form is:
        y_t := y_avg_sub + 1/(n-1) * (x_t - x_avg).T @ fisher_info_mtx @ (X_sub - x_avg).T @ (y_sub - y_avg_sub)

        :param x_t: (np.array) A single row element test data, 1D (k, 1). k is the number of features.
        :param relev_ratio_threshold: (float) Optional. The subsample ratio to use for predicting values ranked by
            relevance, must be a number between [0, 1]. For example, 0.6 corresponds to the top 60 percentile data
            ranked by relevance to x_t. Defaults to 1.
        :return: (Tuple[float, float]) The predicted result and associated standard deviation.
        """
        # Get subsample based on relevance threshold
        X_sub, Y_sub, _, std = self.find_subsample(x_t, relev_ratio_threshold, above=True)

        n_sub = len(Y_sub)
        if n_sub == 0:
            return float(self.Y_avg), 0.0

        # Calculate subsample statistics
        y_avg_sub = np.mean(Y_sub)

        # Use matrix form for prediction
        # y_t := y_avg_sub + 1/(n-1) * (x_t - x_avg).T @ fisher_info_mtx @ (X_sub - x_avg).T @ (y_sub - y_avg_sub)
        x_t_centered = x_t - self.X_avg
        X_sub_centered = X_sub - self.X_avg
        y_sub_centered = Y_sub - y_avg_sub

        prediction = y_avg_sub + (1 / (n_sub - 1)) * x_t_centered.T @ self.fisher_info_mtx @ X_sub_centered.T @ y_sub_centered

        return float(prediction), float(std)

    def find_subsample(self, x_t: np.array, relev_ratio_threshold: float = 1, above: bool = True) \
            -> Tuple[np.array, np.array, np.array, float]:
        """
        Find the subsamples of X and Y in the training set by relevance above or below a given threshold with x_t.

        For example, if relev_ratio_threshold=0.3, above=True, then it finds the top 30 percentile.
        If relev_ratio_threshold=0.3, above=False, then it finds the bottom 70 percentile.

        The standard deviation is calculated as the sqrt of the variance of y_t hat, the prediction w.r.t. x_t:
        var_yt_hat = [(n-1)/n^2 * var_y] + [1/n * y_mean^2] + [var_y/n + y_mean^2/(n-1)]*var_r, where
        var_y is the subsample variance of Y, y_mean is the subsample average of Y, var_r is the subsample variance of
        relevance.

        :param x_t: (np.array) A single row element test data, 1D (k, 1). k is the number of features.
        :param relev_ratio_threshold: (float) Optional. The subsample ratio to use for predicting values ranked by
            relevance, must be a number between [0, 1].
        :param above: (bool) Optional. Whether to find the subsample above the threshold or below the threshold.
        :return: (Tuple[np.array, np.array, np.array, float]) The subsample for X, for Y, the corresponding
            indices to select the subsample and the std.
        """
        # Calculate relevance for each training sample with x_t
        relevances = np.array([self.calc_relevance(x_i, x_t) for x_i in self.X_train])

        # Determine threshold percentile
        if above:
            threshold_value = np.percentile(relevances, (1 - relev_ratio_threshold) * 100)
            indices = np.where(relevances >= threshold_value)[0]
        else:
            threshold_value = np.percentile(relevances, relev_ratio_threshold * 100)
            indices = np.where(relevances <= threshold_value)[0]

        # Get subsamples
        X_sub = self.X_train[indices]
        Y_sub = self.Y_train[indices]
        relevances_sub = relevances[indices]

        # Calculate standard deviation using the formula from docstring
        n_sub = len(Y_sub)
        if n_sub > 1:
            var_y = np.var(Y_sub, ddof=1)
            y_mean = np.mean(Y_sub)
            var_r = np.var(relevances_sub, ddof=1)

            var_yt_hat = ((n_sub - 1) / n_sub**2 * var_y +
                          1 / n_sub * y_mean**2 +
                          (var_y / n_sub + y_mean**2 / (n_sub - 1)) * var_r)
            std = np.sqrt(max(0, var_yt_hat))
        else:
            std = 0.0

        return X_sub, Y_sub, indices, std

    @staticmethod
    def _calc_cov_and_fisher(X: np.array, check_condi_num: bool = False) -> Tuple[np.array, np.array]:
        """
        Find the (non-biased) covariance matrix and its inverse (fisher info matrix).

        i.e., cov = X.T @ X / (n-1), fisher_info_mtx = (n-1) inv(X.T @ X)

        :param X: (np.array) The 2D (n-by-k) independent data vector, n: num of instances, k: num of variables
            or features.
        :param check_condi_num: (bool) Optional. Whether to check the condition number of the covariance matrix and
            fisher info matrix from the training data X (Their values are the same). If this number is too large then it
            may lead to numerical issues. Defaults to False.
        :return: (Tuple[np.array, np.array]) The covariance matrix and its inverse.
        """
        n = X.shape[0]

        # Calculate covariance matrix: cov = X.T @ X / (n-1)
        cov_mtx = X.T @ X / (n - 1)

        # Calculate fisher info matrix: fisher_info_mtx = (n-1) * inv(X.T @ X)
        fisher_info_mtx = np.linalg.inv(cov_mtx) / (n - 1)

        if check_condi_num:
            cond_num = np.linalg.cond(cov_mtx)
            if cond_num > 1e10:
                warnings.warn(f"Condition number is {cond_num:.2e}, which may lead to numerical instability.")

        return cov_mtx, fisher_info_mtx

    def calc_relevance(self, x_i: np.array, x_j: np.array, fisher_info_mtx: np.array = None) -> float:
        """
        Calculate relevance of x_i and x_j: r(x_i, x_j).

        r(x_i, x_j) := sim(x_i, x_j) + info(x_i) + info(x_j)

        :param x_i: (np.array) 1D (k, ) dependent data vector for an instance where k is the number of features.
        :param x_j: (np.array) 1D (k, ) dependent data vector for an instance where k is the number of features.
        :param fisher_info_mtx: (np.array) Optional. 2D (k, k) matrix for the whole training data. Defaults to the
            fisher info matrix stored in the class calculated using training data.
        :return: (float) The relevance value.
        """
        sim = self.calc_sim(x_i, x_j, fisher_info_mtx)
        info_i = self.calc_info(x_i, fisher_info_mtx)
        info_j = self.calc_info(x_j, fisher_info_mtx)

        relevance = sim + info_i + info_j

        return float(relevance)

    def calc_sim(self, x_i: np.array, x_j: np.array, fisher_info_mtx: np.array = None) -> float:
        """
        Calculate the similarity of x_i and x_j: sim(x_i, x_j)

        sim(x_i, x_j) := -1/2 * (x_i - x_j).T @ fisher_info @ (x_i - x_j)

        :param x_i: (np.array) 1D (k, ) dependent data vector for an instance where k is the number of features.
        :param x_j: (np.array) 1D (k, ) dependent data vector for an instance where k is the number of features.
        :param fisher_info_mtx: (np.array) Optional. 2D (k, k) matrix for the whole training data. Defaults to the
            fisher info matrix stored in the class calculated using training data.
        :return: (float) The value of similarity.
        """
        if fisher_info_mtx is None:
            fisher_info_mtx = self.fisher_info_mtx

        diff = x_i - x_j
        sim = -0.5 * diff.T @ fisher_info_mtx @ diff

        return float(sim)

    def calc_info(self, x_i: np.array, fisher_info_mtx: np.array = None) -> float:
        """
        Calculate the informativeness of x_i: info(x_i)

        info(x_i) := 1/2 * (x_i - x_avg).T @ fisher_info @ (x_i - x_avg)
        Here x_avg is the training data average for each column.

        :param x_i: (np.array) 1D (k, ) dependent data vector for an instance where k is the number of features.
        :param fisher_info_mtx: (np.array) Optional. 2D (k, k) matrix for the whole training data. Defaults to the
            fisher info matrix stored in the class calculated using training data.
        :return: (float) The informativeness value.
        """
        if fisher_info_mtx is None:
            fisher_info_mtx = self.fisher_info_mtx

        diff = x_i - self.X_avg
        info = 0.5 * diff.T @ fisher_info_mtx @ diff

        return float(info)
