import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from tinynav.core.map_node import MapNode


class MapEpochTests(unittest.TestCase):
    def test_reset_discards_old_estimator_coordinates_but_keeps_navigation_intent(self):
        old_graph = object()
        node = NS(
            get_clock=lambda: NS(now=lambda: NS(nanoseconds=100)),
            T_from_map_to_odom=np.eye(4),
            relocalization_poses={1: np.eye(4)},
            relocalization_pose_weights={1: 1.0},
            odom={1: np.eye(4)},
            pose_graph_used_pose={1: np.eye(4)},
            last_keyframe_timestamp=1,
            last_keyframe_image="old",
            latest_odom_pose=np.eye(4),
            isam=old_graph,
            cached_nav_path_in_map=[1, 2],
            cached_nav_path_poi_index=1,
            poi_index=2,
            pois={"2": {"position": [10, 4, 0]}},
            _epoch_pub=Mock(),
        )
        MapNode.reset_localization_epoch(node, None)
        self.assertIsNone(node.T_from_map_to_odom)
        self.assertFalse(node.odom)
        self.assertFalse(node.relocalization_poses)
        self.assertIsNot(node.isam, old_graph)
        self.assertEqual(node.poi_index, 2)
        self.assertEqual(node.pois["2"]["position"], [10, 4, 0])
        self.assertEqual(node._epoch_pub.publish.call_args.args[0].data, 100)

    def test_queued_old_keyframe_cannot_rebuild_old_epoch(self):
        node = NS(_localization_boundary_ns=100, keyframe_mapping=Mock())
        old = NS(header=NS(stamp=NS(sec=0, nanosec=99)))
        MapNode.keyframe_callback(node, old, old, old)
        node.keyframe_mapping.assert_not_called()

    def test_restoring_may_replan_while_motion_is_still_disarmed(self):
        import json

        node = NS(_localization_hold=True)
        MapNode.recovery_status(
            node,
            NS(
                data=json.dumps(
                    {"active": True, "phase": "restoring", "health": {"stable": True}}
                )
            ),
        )
        self.assertFalse(node._localization_hold)
        MapNode.recovery_status(
            node,
            NS(
                data=json.dumps(
                    {"active": True, "phase": "observing", "health": {"stable": True}}
                )
            ),
        )
        self.assertTrue(node._localization_hold)
