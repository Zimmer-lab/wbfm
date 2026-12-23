import unittest

import numpy as np
import pandas as pd
from wbfm.utils.external.utils_pandas import check_if_fully_sparse, to_sparse_multiindex
from wbfm.utils.projects.utils_consolidation import calc_split_dict_z_threshold
from wbfm.utils.general.high_performance_pandas import get_names_from_df, insert_value_in_sparse_df
from wbfm.utils.tracklets.utils_tracklets import (build_tracklets_dfs, get_time_overlap_of_candidate_tracklet,
                                                 split_all_tracklets_at_once,
                                                 split_tracklet_within_sparse_dataframe)


class TestTrackletSplitting(unittest.TestCase):

    def test_bipartite_stitching_preserves_last_z_plane(self):
        from wbfm.utils.segmentation.util.utils_postprocessing import bipartite_stitching

        # Local labels change between planes. The second object starts in the last pair.
        planes = np.zeros((3, 10, 10), dtype=np.uint16)
        planes[:, 1:4, 1:4] = np.array([3, 7, 2])[:, None, None]
        planes[1:, 5:8, 5:8] = np.array([2, 9])[:, None, None]
        stitched, _ = bipartite_stitching(planes)
        np.testing.assert_array_equal(stitched > 0, planes > 0)
        self.assertEqual(len(np.unique(stitched[:, 1:4, 1:4])), 1)
        self.assertEqual(len(np.unique(stitched[1:, 5:8, 5:8])), 1)
        self.assertNotEqual(stitched[-1, 1, 1], stitched[-1, 5, 5])

    def test_last_pair_extends_and_starts_tracklets(self):
        pairs = {(0, 1): [(0, 1, .9)], (1, 2): [(1, 2, .8), (0, 0, .7)]}
        df = build_tracklets_dfs(pairs)
        self.assertEqual(df.slice_ind.tolist(), [[0, 1, 2], [1, 2]])
        self.assertEqual(df.all_ind_local.tolist(), [[0, 1, 2], [0, 0]])

    def test_gaps_do_not_become_assigned_tracklets(self):
        df = pd.DataFrame({(self.neuron_name, 'z'): [np.nan, 2., 2., np.nan, 3., 9., np.nan]})
        for data in (df, df.astype(pd.SparseDtype(float, np.nan))):
            splits = calc_split_dict_z_threshold(data, self.neuron_name, z_threshold=3)
            self.assertEqual(splits[self.neuron_name], [4, 5])
            _, pieces, _ = split_all_tracklets_at_once(data, splits, name_mode='neuron')
            self.assertEqual([p.dropna().index.tolist() for p in pieces], [[1, 2], [4], [5]])

    def setUp(self) -> None:
        self.neuron_name = 'neuron_001'
        self.cols = [(self.neuron_name, 'z'), (self.neuron_name, 'x')]
        tmp_df = pd.DataFrame({(self.neuron_name, 'z'): list(range(20)),
                              (self.neuron_name, 'x'): 10*np.array(list(range(20)))})
        self.df = tmp_df

    def test_split_with_sparse_and_dense_columns(self):
        """E.g. if only some columns of a tracklet were changed"""
        sparse = self.df.astype(float).astype(pd.SparseDtype(float, np.nan))
        for dense_columns in ([], self.cols[:1], self.cols):
            df = sparse.copy()
            for col in dense_columns:
                df[col] = df[col].sparse.to_dense()
            success, df_split, old_name, new_name = split_tracklet_within_sparse_dataframe(
                df, 11, self.neuron_name, name_mode='neuron', verbose=0)
            self.assertTrue(success)
            self.assertTrue(check_if_fully_sparse(df_split))
            self.assertEqual(df_split[old_name].dropna()['x'].tolist(), [10 * i for i in range(11)])
            self.assertEqual(df_split[new_name].dropna()['x'].tolist(), [10 * i for i in range(11, 20)])

            columns = pd.MultiIndex.from_tuples(self.cols)
            df = insert_value_in_sparse_df(df, 3, columns, [-1., np.nan])
            self.assertEqual(df.iloc[3].to_numpy(dtype=float).tolist()[0], -1)
            self.assertTrue(np.isnan(df.iloc[3, 1]))
            self.assertEqual(df.iloc[4].to_numpy(dtype=float).tolist(), [4, 40])

    def test_single_split(self):

        i_split = 11
        name = self.neuron_name
        successfully_split, df_split, left_name, right_name = \
            split_tracklet_within_sparse_dataframe(self.df, i_split, name, name_mode='neuron')
        self.assertTrue(successfully_split)

        # Should keep the old name, and add a new one
        expected_names = ['neuron_001', 'neuron_002']
        split_names = get_names_from_df(df_split)
        self.assertEqual(expected_names, split_names)

        # Two columns per neuron; test that the lengths are correct
        expected_lens = [11, 11, 9, 9]
        split_lens = list(df_split.count())
        self.assertEqual(expected_lens, split_lens)

        # Specific indices are correct
        expected_indices = [list(range(11)), list(range(11, 20))]
        split_indices = [list(df_split[name].dropna(axis=0).index) for name in split_names]
        self.assertEqual(expected_indices, split_indices)

        # Test that they are sparse
        df_split_sparse = to_sparse_multiindex(df_split)
        self.assertTrue(check_if_fully_sparse(df_split_sparse))

    def test_split_and_time_overlap_in_mixed_table(self):
        # Real tables have unsorted names, and both sparse and dense columns
        x = np.arange(6.)
        names = ['tracklet_0000003', 'tracklet_0000001', 'tracklet_0000002']
        df = pd.DataFrame({(n, c): np.where((x >= a) & (x < b), x, np.nan)
                           for n, a, b in zip(names, (0, 2, 4), (4, 5, 6)) for c in ('z', 'x')})
        for c in ('z', 'x'):
            df[names[1], c] = df[names[1], c].astype(pd.SparseDtype(float, np.nan))
        before = df.copy()

        overlap = get_time_overlap_of_candidate_tracklet(names[1], [names[0], names[2]], df)
        self.assertEqual({n: list(t) for n, t in overlap.items()}, {names[0]: [2, 3], names[2]: [4]})
        self.assertIsNone(get_time_overlap_of_candidate_tracklet(names[0], [names[2]], df))

        success, df_split, old_name, new_name = split_tracklet_within_sparse_dataframe(df, 3, names[1], verbose=0)
        self.assertTrue(success)
        self.assertEqual((old_name, new_name), (names[1], 'tracklet_0000004'))
        pd.testing.assert_frame_equal(df, before)  # The original table is not modified
        self.assertEqual(list(dict.fromkeys(df_split.columns.get_level_values(0))), [*names, new_name])
        self.assertEqual([df_split[n, 'z'].dropna().index.tolist() for n in (old_name, new_name)], [[2], [3, 4]])
        for n in (names[0], names[2]):
            pd.testing.assert_frame_equal(df_split[n], df[n])

    def test_multi_split(self):

        i_splits = [15, 10, 5]
        name = self.neuron_name
        df = self.df.copy()
        for i_split in i_splits:
            successfully_split, df, left_name, right_name = \
                split_tracklet_within_sparse_dataframe(df, i_split, name, name_mode='neuron')
            self.assertTrue(successfully_split)

        df_split = df

        # Should keep the old name, and add a new one
        expected_names = ['neuron_001', 'neuron_002', 'neuron_003', 'neuron_004']
        split_names = get_names_from_df(df_split)
        self.assertEqual(expected_names, split_names)

        # Two columns per neuron; test that the lengths are correct
        expected_lens = [5, 5, 5, 5, 5, 5, 5, 5]
        split_lens = list(df_split.count())
        self.assertEqual(expected_lens, split_lens)

        # Specific indices are correct
        expected_indices = [list(range(5)), list(range(15, 20)), list(range(10, 15)), list(range(5, 10))]
        split_indices = [list(df_split[name].dropna(axis=0).index) for name in split_names]
        self.assertEqual(expected_indices, split_indices)

        # Test that they are sparse
        df_split_sparse = to_sparse_multiindex(df_split)
        self.assertTrue(check_if_fully_sparse(df_split_sparse))

    def test_split_several_at_once(self):
        split_list_dict = {self.neuron_name: [10, 15]}
        df_split, all_new_tracklets, name_mapping = split_all_tracklets_at_once(self.df, split_list_dict, name_mode='neuron')

        # Generated names are correct
        expected_names = ['neuron_002', 'neuron_003', 'neuron_004']
        split_names = get_names_from_df(df_split)
        self.assertEqual(expected_names, split_names)

        # Two columns per neuron; test that the lengths are correct
        expected_lens = [10, 10, 5, 5, 5, 5]
        split_lens = list(df_split.count())
        self.assertEqual(expected_lens, split_lens)

        # Specific indices are correct
        expected_indices = [list(range(10)), list(range(10, 15)), list(range(15, 20))]
        split_indices = [list(t.dropna(axis=0).index) for t in all_new_tracklets]
        self.assertEqual(expected_indices, split_indices)

        # Test that they are sparse
        df_split_sparse = to_sparse_multiindex(df_split)
        self.assertTrue(check_if_fully_sparse(df_split_sparse))

    def test_split_out_of_order(self):
        split_list_dict = {self.neuron_name: [15, 10]}
        df_split, all_new_tracklets, name_mapping = split_all_tracklets_at_once(self.df, split_list_dict, name_mode='neuron')

        expected_names = ['neuron_002', 'neuron_003', 'neuron_004']
        split_names = get_names_from_df(df_split)
        self.assertEqual(expected_names, split_names)

        # Two columns per neuron
        expected_lens = [10, 10, 5, 5, 5, 5]
        split_lens = list(df_split.count())
        self.assertEqual(expected_lens, split_lens)

        # Specific indices
        expected_indices = [list(range(10)), list(range(10, 15)), list(range(15, 20))]
        split_indices = [list(t.dropna(axis=0).index) for t in all_new_tracklets]
        self.assertEqual(expected_indices, split_indices)

        # Test that they are sparse
        df_split_sparse = to_sparse_multiindex(df_split)
        self.assertTrue(check_if_fully_sparse(df_split_sparse))

    def test_split_based_on_z(self):
        # Modify the z column of the dataframe to create a large jump
        df = self.df.copy()
        df[(self.neuron_name, 'z')] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]

        split_list_dict = calc_split_dict_z_threshold(df, self.neuron_name, z_threshold=3)

        expected_split_dict = {self.neuron_name: [10, 15]}
        self.assertEqual(expected_split_dict, split_list_dict)

        # Split and check all the same as above
        df_split, all_new_tracklets, name_mapping = split_all_tracklets_at_once(df, split_list_dict, name_mode='neuron')

        # Generated names are correct
        expected_names = ['neuron_002', 'neuron_003', 'neuron_004']
        split_names = get_names_from_df(df_split)
        self.assertEqual(expected_names, split_names)

        # Two columns per neuron
        expected_lens = [10, 10, 5, 5, 5, 5]
        split_lens = list(df_split.count())
        self.assertEqual(expected_lens, split_lens)

        # Specific indices
        expected_indices = [list(range(10)), list(range(10, 15)), list(range(15, 20))]
        split_indices = [list(t.dropna(axis=0).index) for t in all_new_tracklets]
        self.assertEqual(expected_indices, split_indices)

        # Check that the z values are correct
        expected_z_values = [list(range(10)), list(range(5)), list(range(5))]
        split_z_values = [list(t.dropna(axis=0)['z']) for t in all_new_tracklets]
        self.assertEqual(expected_z_values, split_z_values)

        # Test that they are sparse
        df_split_sparse = to_sparse_multiindex(df_split)
        self.assertTrue(check_if_fully_sparse(df_split_sparse))


    # def test_pipeline_split_function(self):
    #     # Use wiggle_tracklet_endpoint_to_remove_conflict to split the tracklet
    #     # and check that the split is correct
    #
    #     # First, add some nan points to the dataframe
    #     df = self.df.copy()
    #     df.loc[:5, (self.neuron_name, slice(None))] = np.nan
    #     covering_tracklet_names = [self.neuron_name]
    #
    #     # Second, add the candidate tracklet that will be added to this neuron
    #     # Should be a multi-index dataframe with columns 'x' and 'z', of the same length as df
    #     # The index should be the same as df
    #     candidate_name = 'tracklet_0000001'
    #     df_candidate = pd.DataFrame({(candidate_name, 'z'): list(range(20)),
    #                                  (candidate_name, 'x'): 10*np.array(list(range(20)))})
    #     # Create an overlap from 6 to 7
    #     true_split_point = 5
    #     candidate_end_point = 9
    #     df_candidate.loc[candidate_end_point:, (candidate_name, slice(None))] = np.nan
    #     # Concatenate the two dataframes
    #     df_tracklets = pd.concat([df, df_candidate], axis=1)
    #
    #     i_tracklet = get_names_from_df(df_tracklets).index(candidate_name)
    #
    #     # Go through the steps of the pipeline. See: calc_covering_from_distances
    #     t = df_tracklets.index
    #     is_nan = df_tracklets[candidate_name]['x'].isnull()
    #     newly_covered_times = list(t[~is_nan])
    #
    #     # Make sure there is a conflict
    #     time_conflicts = get_time_overlap_of_candidate_tracklet(
    #         candidate_name, covering_tracklet_names, df_tracklets
    #     )
    #     self.assertTrue(len(time_conflicts) > 0)
    #
    #     # Split the tracklet
    #     allowed_number_of_conflict_points = 3
    #
    #     new_candidate_name, df_tracklets_new, i_tracklet_new, successfully_split = \
    #         wiggle_tracklet_endpoint_to_remove_conflict(allowed_number_of_conflict_points, candidate_name,
    #                                                     time_conflicts, df_tracklets, i_tracklet, newly_covered_times)
    #
    #     # Check that the split was successful
    #     self.assertTrue(successfully_split)
    #
    #     # Check that the candidate name was kept the same, because they split was on the past (left) side
    #     self.assertEqual(candidate_name, new_candidate_name)
    #
    #     # Check that the index is unchanged
    #     self.assertEqual(i_tracklet, i_tracklet_new)
    #
    #     # Check that the dataframe has a new column for the split tracklet
    #     new_names = get_names_from_df(df_tracklets_new)
    #     expected_names = [self.neuron_name, candidate_name, 'tracklet_0000002']
    #     self.assertEquals(expected_names, new_names)
    #
    #     print(df_tracklets_new)
    #
    #     # Check that the split point is correct by checking the non-nan values in each tracklet
    #     expected_nonnan_new_candidate = list(range(true_split_point))
    #     nonnan_new_candidate = list(df_tracklets_new[candidate_name].dropna(axis=0).index)
    #     self.assertEqual(expected_nonnan_new_candidate, nonnan_new_candidate)
    #
    #     expected_nonnan_new_tracklet = list(range(true_split_point, candidate_end_point+1))
    #     nonnan_new_tracklet = list(df_tracklets_new['tracklet_0000002'].dropna(axis=0).index)
    #     self.assertEqual(expected_nonnan_new_tracklet, nonnan_new_tracklet)
