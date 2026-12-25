import unittest
import pandas as pd
from replay import model, replay

class ForecastTests(unittest.TestCase):
    def test_distribution(self):
        scores = replay()
        self.assertEqual(len(scores), 81)
        self.assertTrue(scores.prob.ge(0).all())
        self.assertAlmostEqual(scores.prob.sum(), 1)
        self.assertAlmostEqual(sum(model.outcome_probs(scores).values()), 1)

    def test_replay(self):
        scores = replay()
        self.assertEqual(tuple(scores.iloc[0, :2]), (0, 2))
        self.assertAlmostEqual(model.outcome_probs(scores)['away'], .792, delta=.001)

    def test_temporal_cutoff(self):
        # Synthetic fixture list. Same-day and future scores must not affect predictions.
        df = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=512),
            'home_team': ['A','B','C','D'] * 128,
            'away_team': ['B','C','D','A'] * 128,
            'home_score': [1,0,2,3] * 128,
            'away_score': [0,1,2,0] * 128,
            'neutral': True, 'tournament': 'Friendly'
        })
        match = df.iloc[505].copy()
        first = model.predict_for_backtest_match(df, match)
        self.assertIsNotNone(first)
        df.loc[df.date >= match.date, 'home_score'] = 9
        second = model.predict_for_backtest_match(df, match)
        for key in ['p_home','p_draw','p_away']:
            self.assertAlmostEqual(first[key], second[key])

if __name__ == '__main__':
    unittest.main()
