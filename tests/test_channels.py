import unittest
import numpy as np

from aerodive.profiles import COLOR_MAPS, RECOVERY_MAPS, DESCENT_MAPS
from aerodive.travel_session import policy_mosaic
from aerodive.travel_io import mosaic
from scripts.check_channels import compare


class ColorTests(unittest.TestCase):
    def test_reference_and_ambiguous_images(self):
        wire = np.full((256,256,3), [13,72,201], dtype=np.uint8)
        self.assertEqual(compare(wire,wire)["order"],"rgb")
        self.assertEqual(compare(wire,wire[:,:,::-1])["order"],"bgr")
        gray = np.zeros_like(wire)
        self.assertEqual(compare(gray,gray)["order"],"unknown")

    def test_rgb3_boundary_only(self):
        wire = np.random.default_rng(7).integers(0,256,(5,256,256,3),dtype=np.uint8)
        baseline = wire.copy()
        old = np.array(policy_mosaic(wire, RECOVERY_MAPS))
        new = np.array(policy_mosaic(wire, COLOR_MAPS))
        np.testing.assert_array_equal(old,np.array(mosaic(wire)))
        np.testing.assert_array_equal(new,old[:,:,::-1])
        np.testing.assert_array_equal(new,np.array(policy_mosaic(wire,COLOR_MAPS)))
        np.testing.assert_array_equal(new,np.array(policy_mosaic(wire,DESCENT_MAPS)))
        np.testing.assert_array_equal(wire,baseline)
