import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ABT"))

from ab import (  # noqa: E402
    check_sample_ratio_mismatch,
    estimate_required_sample_size,
    extract_and_transform,
    generate_mock_data,
    run_ab_test,
)


class TestABPipeline(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")

    def tearDown(self):
        self.conn.close()

    def test_generate_and_extract_filters_non_positive_sessions(self):
        count = generate_mock_data(self.conn, n_users=2000, seed=7)
        self.assertEqual(count, 2000)

        df = extract_and_transform(self.conn)
        self.assertGreater(len(df), 0)
        self.assertTrue((df["session_duration_sec"] > 0).all())
        self.assertSetEqual(set(df["variant"].unique()), {"A", "B"})

    def test_srm_check_balanced_vs_imbalanced(self):
        generate_mock_data(self.conn, n_users=5000, seed=42)
        df = extract_and_transform(self.conn)
        srm_ok = check_sample_ratio_mismatch(df)
        self.assertFalse(srm_ok["has_srm"])

        # Force heavy imbalance toward variant A
        imbalanced = df[df["variant"] == "A"].iloc[:1000]
        srm_bad = check_sample_ratio_mismatch(imbalanced)
        self.assertTrue(srm_bad["has_srm"])

    def test_run_ab_test_returns_expected_keys_and_significance(self):
        generate_mock_data(
            self.conn,
            n_users=20000,
            control_retention_rate=0.20,
            treatment_retention_rate=0.30,
            seed=123,
        )
        df = extract_and_transform(self.conn)
        results = run_ab_test(df, alpha=0.05)

        expected_keys = {
            "control_n",
            "treatment_n",
            "control_mean",
            "treatment_mean",
            "absolute_diff",
            "relative_improvement",
            "t_stat",
            "p_value",
            "ci_lower",
            "ci_upper",
            "significant",
        }
        self.assertSetEqual(set(results.keys()), expected_keys)
        self.assertTrue(results["significant"])
        self.assertGreater(results["treatment_mean"], results["control_mean"])

    def test_estimate_required_sample_size(self):
        n_per_group = estimate_required_sample_size(0.25, 0.068, alpha=0.05, power=0.80)
        self.assertGreater(n_per_group, 10000)
        with self.assertRaises(ValueError):
            estimate_required_sample_size(1.5, 0.05)


if __name__ == "__main__":
    unittest.main()
