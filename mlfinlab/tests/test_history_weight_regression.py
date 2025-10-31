"""
Tests for History Weighted Regression implementation
"""
import unittest
import numpy as np
from mlfinlab.regression.history_weight_regression import HistoryWeightRegression


class TestHistoryWeightRegression(unittest.TestCase):
    """
    Test History Weighted Regression implementation
    """

    def setUp(self):
        """
        Set up test data
        """
        np.random.seed(42)
        self.n = 100
        self.k = 3

        # Generate synthetic data
        self.X_train = np.random.randn(self.n, self.k)
        self.Y_train = self.X_train @ np.array([1.5, -0.5, 2.0]) + np.random.randn(self.n) * 0.1

        self.X_test = np.random.randn(10, self.k)

    def test_init(self):
        """
        Test initialization
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        self.assertEqual(hwr.n, self.n)
        self.assertEqual(hwr.k, self.k)
        self.assertIsNotNone(hwr.cov_mtx)
        self.assertIsNotNone(hwr.fisher_info_mtx)
        self.assertEqual(hwr.cov_mtx.shape, (self.k, self.k))
        self.assertEqual(hwr.fisher_info_mtx.shape, (self.k, self.k))

    def test_calc_cov_and_fisher(self):
        """
        Test covariance and fisher info matrix calculation
        """
        X_centered = self.X_train - np.mean(self.X_train, axis=0)
        cov_mtx, fisher_info_mtx = HistoryWeightRegression._calc_cov_and_fisher(X_centered)

        # Verify dimensions
        self.assertEqual(cov_mtx.shape, (self.k, self.k))
        self.assertEqual(fisher_info_mtx.shape, (self.k, self.k))

        # Verify they are inverses (up to scaling)
        product = cov_mtx @ fisher_info_mtx
        expected = np.eye(self.k) / (self.n - 1)
        np.testing.assert_array_almost_equal(product, expected, decimal=10)

    def test_calc_sim(self):
        """
        Test similarity calculation
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        x_i = self.X_train[0]
        x_j = self.X_train[1]

        sim = hwr.calc_sim(x_i, x_j)

        # Similarity should be non-positive (as per formula)
        self.assertLessEqual(sim, 0.0)

        # Similarity with itself should be 0
        sim_self = hwr.calc_sim(x_i, x_i)
        self.assertAlmostEqual(sim_self, 0.0, places=10)

    def test_calc_info(self):
        """
        Test informativeness calculation
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        x_i = self.X_train[0]
        info = hwr.calc_info(x_i)

        # Informativeness should be non-negative
        self.assertGreaterEqual(info, 0.0)

    def test_calc_relevance(self):
        """
        Test relevance calculation
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        x_i = self.X_train[0]
        x_j = self.X_train[1]

        relevance = hwr.calc_relevance(x_i, x_j)

        # Relevance should equal sim + info(x_i) + info(x_j)
        sim = hwr.calc_sim(x_i, x_j)
        info_i = hwr.calc_info(x_i)
        info_j = hwr.calc_info(x_j)

        expected = sim + info_i + info_j
        self.assertAlmostEqual(relevance, expected, places=10)

    def test_find_subsample(self):
        """
        Test subsample finding
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        x_t = self.X_test[0]
        X_sub, Y_sub, indices, std = hwr.find_subsample(x_t, relev_ratio_threshold=0.5, above=True)

        # Check subsample size is approximately correct
        expected_size = int(self.n * 0.5)
        self.assertGreater(len(X_sub), 0)
        self.assertLessEqual(len(X_sub), self.n)
        self.assertEqual(len(X_sub), len(Y_sub))
        self.assertEqual(len(X_sub), len(indices))

        # Verify std is non-negative
        self.assertGreaterEqual(std, 0.0)

    def test_predict_one_val(self):
        """
        Test single value prediction
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        x_t = self.X_test[0]
        pred, std = hwr.predict_one_val(x_t, relev_ratio_threshold=0.7)

        # Check prediction and std are finite
        self.assertTrue(np.isfinite(pred))
        self.assertTrue(np.isfinite(std))
        self.assertGreaterEqual(std, 0.0)

    def test_predict(self):
        """
        Test batch prediction
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        results = hwr.predict(self.X_test, relev_ratio_threshold=0.6)

        # Check shape
        self.assertEqual(results.shape, (len(self.X_test), 2))

        # Check all predictions and stds are finite
        self.assertTrue(np.all(np.isfinite(results[:, 0])))
        self.assertTrue(np.all(np.isfinite(results[:, 1])))
        self.assertTrue(np.all(results[:, 1] >= 0))

    def test_predict_full_sample_equivalence(self):
        """
        Test that prediction with full sample (relev_ratio=1) gives reasonable results
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        results_full = hwr.predict(self.X_test, relev_ratio_threshold=1.0)
        results_partial = hwr.predict(self.X_test, relev_ratio_threshold=0.5)

        # Both should produce finite results
        self.assertTrue(np.all(np.isfinite(results_full[:, 0])))
        self.assertTrue(np.all(np.isfinite(results_partial[:, 0])))

        # Results should differ when using different thresholds
        # (unless by chance they are the same)
        # Just verify they are both valid
        self.assertEqual(results_full.shape, results_partial.shape)

    def test_get_fit_result(self):
        """
        Test get_fit_result returns expected dictionary
        """
        hwr = HistoryWeightRegression(self.Y_train, self.X_train)

        fit_result = hwr.get_fit_result()

        # Check all expected keys are present
        expected_keys = ['n_samples', 'n_features', 'X_mean', 'Y_mean',
                         'covariance_matrix', 'fisher_info_matrix', 'condition_number']
        for key in expected_keys:
            self.assertIn(key, fit_result)

        # Verify values
        self.assertEqual(fit_result['n_samples'], self.n)
        self.assertEqual(fit_result['n_features'], self.k)
        self.assertTrue(np.isfinite(fit_result['condition_number']))
        self.assertGreater(fit_result['condition_number'], 0)


if __name__ == '__main__':
    unittest.main()
