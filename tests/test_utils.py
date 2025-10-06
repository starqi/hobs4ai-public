from typing import Any
import unittest
from unittest.mock import patch
import pandas as pd
from src.util.utils import chunk, brute_force_top_k, pick_random_output_proportionally

# AI generated
class TestUtils(unittest.TestCase):

    # Tests for chunk

    def test_chunk_normal(self):
        self.assertEqual(chunk([1,2,3,4,5], 2), [[1,2],[3,4],[5]])
        self.assertEqual(chunk([1,2,3,4], 2), [[1,2],[3,4]])
        self.assertEqual(chunk([1], 1), [[1]])
        self.assertEqual(chunk([1,2,3], 5), [[1,2,3]])
        self.assertEqual(chunk([1,2,3,4,5,6], 3), [[1,2,3],[4,5,6]])
        self.assertEqual(chunk([], 2), [])

    def test_chunk_invalid_size(self):
        with self.assertRaises(Exception):
            chunk([1,2,3], 0)
        with self.assertRaises(Exception):
            chunk([1,2,3], -1)

    # Tests for brute_force_top_k

    def test_brute_force_top_k_normal(self):
        items = [('a', 1.0), ('b', 3.0), ('c', 2.0)]
        self.assertEqual(brute_force_top_k(items, 2), [('b', 3.0), ('c', 2.0)])
        self.assertEqual(brute_force_top_k(items, 1), [('b', 3.0)])
        self.assertEqual(brute_force_top_k(items, 3), [('b', 3.0), ('c', 2.0), ('a', 1.0)])
        self.assertEqual(brute_force_top_k(items, 5), [('b', 3.0), ('c', 2.0), ('a', 1.0)])

    def test_brute_force_top_k_empty(self):
        self.assertEqual(brute_force_top_k([], 2), [])

    def test_brute_force_top_k_invalid_k(self):
        items = [('a', 1.0), ('b', 3.0)]
        with self.assertRaises(Exception):
            brute_force_top_k(items, 0)
        with self.assertRaises(Exception):
            brute_force_top_k(items, -1)

    def test_brute_force_top_k_duplicates(self):
        items = [('a', 2.0), ('b', 2.0), ('c', 1.0)]
        # Should keep order of first-in for equal scores
        self.assertEqual(brute_force_top_k(items, 2), [('a', 2.0), ('b', 2.0)])
        self.assertEqual(brute_force_top_k(items, 3), [('a', 2.0), ('b', 2.0), ('c', 1.0)])

    # Tests for pick_random_output_proportionally

    def test_pick_random_output_proportionally_deterministic(self):
        df = pd.DataFrame([
            {'_my_hybrid_score': 0.3, 'text': 'A'},
            {'_my_hybrid_score': 0.7, 'text': 'B'},
            {'_my_hybrid_score': 0.2, 'text': 'C'},
        ])
        # Only rows with score > 0.25: A (0.3), B (0.7)
        # C is filtered out
        # Cumulative fractions: [0.3/(0.3+0.7)=0.3, 1.0]
        # So, if random() < 0.3 -> 'A', else -> 'B'
        with patch('random.random', return_value=0.0):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'A')
        with patch('random.random', return_value=0.29):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'A')
        with patch('random.random', return_value=0.3):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'B')
        with patch('random.random', return_value=0.99):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'B')
        with patch('random.random', return_value=1.5): # Out of bounds random still handled
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'B')

    def test_pick_random_output_proportionally_all_filtered(self):
        df = pd.DataFrame([
            {'_my_hybrid_score': 0.1, 'text': 'A'},
            {'_my_hybrid_score': 0.2, 'text': 'B'},
        ])
        self.assertIsNone(pick_random_output_proportionally(df, min_score=0.25))

    def test_pick_random_output_proportionally_empty(self):
        df = pd.DataFrame([], columns=['_my_hybrid_score', 'text'])
        self.assertIsNone(pick_random_output_proportionally(df, min_score=0.25))

    def test_pick_random_output_proportionally_invalid_min_score(self):
        df = pd.DataFrame([
            {'_my_hybrid_score': 0.5, 'text': 'A'}
        ])
        with self.assertRaises(RuntimeError):
            self._pick_random_output_proportionally(df, min_score=0.0)

    def test_pick_random_output_proportionally_single_row(self):
        df = pd.DataFrame([
            {'_my_hybrid_score': 0.5, 'text': 'A'}
        ])
        with patch('random.random', return_value=0.0):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'A')
        with patch('random.random', return_value=0.99):
            self.assertEqual(self._pick_random_output_proportionally(df, min_score=0.25), 'A')

    def _pick_random_output_proportionally(self, *args: Any, **args2: Any) -> str:
        r = pick_random_output_proportionally(*args, **args2)
        if r is None:
            raise Exception('Unexpected: pick_random_output_proportionally returned None')
        return r[1]

if __name__ == '__main__':
    unittest.main()
