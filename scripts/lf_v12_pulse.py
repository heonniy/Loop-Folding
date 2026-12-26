"""lf_v12_roll with a correction that is switched off after a number of tokens: what does it leave behind in the history?  Same arguments as lf_v12_roll.py.
arm name 'pl<n>_..'  the hidden correction (field hx) acts on the first n generated tokens; afterwards the arm is executed as the same string without hx, on the history it has made.
built-in controls: pl0_ must equal the string without hx, pl999_ the string itself (both bitwise)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lf_v12_roll as M  # noqa: E402
Rig, Arm = M.Rig12, M.Arm12


class Pulse(Rig):
    def __init__(self, E, arm, ret=None, mem=None):
        super().__init__(E, arm, ret, mem); g = re.match(r"pl(\d+)_", arm.name); self.left = int(g[1]) if g else None
        if g: q = arm.fields; self.arm0 = Arm(arm.name + "=" + "|".join([q[0], ""] + q[2:]), self.D, self.model_name)

    def corr10(self, *a):                                              # X, Y, a, W, S, si, e, pos, kmax
        if self.left is None or self.left > 0: return super().corr10(*a)
        on, self.arm = self.arm, self.arm0
        try: return super().corr10(*a) if self.arm.h10 is not None else self.correct(*a[:4], None, *a[5:])      # as run10 does for a string without hx (pl0_ checks it)
        finally: self.arm = on

    def run10(self, *a):
        r = super().run10(*a)
        if self.left: self.left -= 1
        return r


Pulse.model_name = sys.argv[sys.argv.index("--model") + 1]; M.Rig12 = Pulse
if __name__ == "__main__": M.main()
