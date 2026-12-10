import unittest

from wbfm.tests.fixtures.cluster_data import cluster_path
from wbfm.utils.general.utils_behavior_annotation import BehaviorCodes
from wbfm.utils.projects.finished_project_data import ProjectData


class TestImmobBehavior(unittest.TestCase):

    def setUp(self) -> None:
        fname = cluster_path("/scratch/neurobiology/zimmer/fieseler/wbfm_projects/2022-12-12_immob/2022-12-13_15-16_ZIM2165_immob_worm9-2022-12-13")
        self.project_data = ProjectData.load_final_project_data_from_config(fname)

    def test_immob_behavior_annotation(self):
        # Check they are not empty
        self.assertTrue(self.project_data.worm_posture_class.has_beh_annotation)

    def test_only_low_res(self):
        # Immobilized behavior is calculated from the traces, thus should be low-res only
        self.assertTrue(self.project_data.worm_posture_class.beh_annotation_already_converted_to_fluorescence_fps)

    def test_has_rev_and_fwd(self):
        # This is the basic set of annotations it should have
        beh_vector = self.project_data.worm_posture_class.beh_annotation(fluorescence_fps=True)
        # (`in` on a Series would check the index, not the values)
        self.assertTrue((beh_vector == BehaviorCodes.REV).any())
        self.assertTrue((beh_vector == BehaviorCodes.FWD).any())
        # One value per volume: immobilized recordings have no high-resolution behaviour video
        self.assertLessEqual(len(beh_vector), self.project_data.num_frames)
        self.assertGreater(len(beh_vector), 0.9 * self.project_data.num_frames)
