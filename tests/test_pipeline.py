import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from train import clean_data, labels_for, FEATURES, ROOT


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv(ROOT / 'data/raw/Country-data.csv')

    def test_invalid_values_and_negative_inflation(self):
        self.raw.loc[0, 'gdpp'] = -1
        self.raw.loc[0, 'inflation'] = -2
        country = self.raw.loc[0, 'country']
        clean, audit = clean_data(self.raw)
        row = clean.set_index('country').loc[country]
        self.assertTrue(np.isnan(row.gdpp))
        self.assertEqual(row.inflation, -2)
        self.assertEqual(audit['missing_or_invalid_values']['gdpp'], 1)

    def test_conflicting_identifiers_rejected(self):
        self.raw.loc[1, 'country'] = self.raw.loc[0, 'country']
        with self.assertRaises(ValueError):
            clean_data(self.raw)

    def test_entirely_missing_feature_rejected(self):
        self.raw['health'] = np.nan
        with self.assertRaises(ValueError):
            clean_data(self.raw)

    def test_exact_cuts_with_tied_heights(self):
        tree = linkage(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), method='single')
        for k in [2, 3]:
            self.assertEqual(len(np.unique(labels_for(tree, k))), k)

    def test_saved_partition_and_profiles(self):
        import joblib
        artifact = joblib.load(ROOT / 'models/country_clustering.joblib')
        countries = pd.read_csv(ROOT / 'results/country_clusters.csv')
        clean = pd.read_csv(ROOT / 'data/processed/countries_clean.csv')
        self.assertEqual(countries.country.tolist(), artifact['countries'])
        np.testing.assert_array_equal(countries.cluster, artifact['labels'])
        z = artifact['preprocessor'].transform(clean[FEATURES])
        tree = np.load(ROOT / 'results/linkage_ward.npy')
        from sklearn.metrics import adjusted_rand_score
        self.assertEqual(adjusted_rand_score(countries.cluster, labels_for(tree, countries.cluster.nunique())), 1)
        self.assertTrue(np.isfinite(z).all())
        profiles = pd.read_csv(ROOT / 'results/cluster_profiles.csv').set_index('cluster')
        self.assertEqual(profiles.countries.sum(), len(countries))
        np.testing.assert_allclose(profiles[FEATURES], countries.groupby('cluster')[FEATURES].mean())


if __name__ == '__main__':
    unittest.main()
