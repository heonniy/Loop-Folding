"""lf_v5 rollout rig: lf_v4_rig.Rig4 (all V4 executors unchanged) + the V5 executors.

Executor dispatch (Rig5.run_arm):
  r2 arms                -> Rig4.run_r2 (V4 two-round linear-feature executor, kept as a control)
  --exec full            -> Rig4.run (all lanes)          --exec pruned|gpruned -> Rig4.run_pruned
V5 executors are added below as they are built (docs/LF_V5_RECOVERY_GUIDED_PARALLEL_FOLDING.md, Q4).
"""
from __future__ import annotations

from .lf_v4_rig import Arm4, Rig4


class Arm5(Arm4):
    pass


class Rig5(Rig4):
    def run_arm(self, h0, e, pos, kmax, ex="full"):
        arm = self.arms[0]
        if arm.r2 is not None:
            assert len(self.arms) == 1, "r2 arms run one per job"
            return self.run_r2(h0, e, pos, kmax)
        if ex != "full":
            return self.run_pruned(h0, e, pos, kmax, grouped=ex == "gpruned")
        return self.run(h0, e, pos, kmax)
