"""/perception/movers' JSON: what mover_node publishes is what the planner and pilot read back."""
import json
import unittest

from tinynav.core import movers_msg as mm


def frame():
    m = mm.Mover(id=7, cls='quadruped', group=1, score=0.8, confirmed=True, frozen=False, x=2.0, y=-1.0, z=0.2,
                 vx=0.5, vy=0.0, cov=[[0.01 * (i == j) for j in range(4)] for i in range(4)], size=[0.7, 0.3, 0.4],
                 yaw=1.2, discs=[[-0.175, 0.23], [0.175, 0.23]], age=0.1)
    return mm.MoversFrame(stamp=12.5, pub_wall=1700000000.25, movers=[m], timing={'lift_ms': 0.7})


class MoversMsgTest(unittest.TestCase):
    def test_round_trip(self):
        f = frame()
        self.assertEqual(mm.decode(mm.encode(f)), f)

    def test_the_covariance_is_the_full_state_one(self):
        cov = json.loads(mm.encode(frame()))['movers'][0]['cov']
        self.assertEqual((len(cov), len(cov[0])), (4, 4))

    def test_an_empty_frame(self):
        f = mm.MoversFrame(stamp=1.0, pub_wall=2.0, movers=[], timing={})
        self.assertEqual(mm.decode(mm.encode(f)), f)


if __name__ == '__main__':
    unittest.main()
