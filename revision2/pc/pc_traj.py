"""Trajectory logging for the positive-control experiment (numpy only; env.py is not modified).

make_traj_env(Base) returns a subclass of Base (FullEnv or the privileged PrivEnv) that records,
for every finished episode, the summary, the events, and the 'lead approach' of the UAVs:

  approach_set  = mean over the teacher's dispatch set S(zone) of
                  dist(position at herald onset, zone center) - dist(position at surge onset, zone center)
  approach_top3 = mean of the three largest such reductions over all UAVs
                  (does not assume that the policy moves the teacher's set)
  surge_approach_set = the same reduction between surge onset and 20 slots later (reactive movement)

All distances in meters. A hovering policy gives about 0; the teacher gives several hundred meters.
"""
import numpy as np

import pc_teacher as T

LOG = []          # one dict per finished episode, in the order the episodes were run


def make_traj_env(Base):
    class TrajEnv(Base):
        def reset(self):
            o = super().reset()
            self._pc_pos = np.zeros((self.T + 1, self.M, 2))
            self._pc_pos[0] = self.uav[:, :2]
            return o

        def step(self, assign, vel_cmd, prio_mix):
            out = super().step(assign, vel_cmd, prio_mix)
            self._pc_pos[self.t] = self.uav[:, :2]
            if out[2]:
                LOG.append(self._pc_record())
            return out

        def _pc_record(self):
            s = self.summary()
            L = self.D_H + self.GAP
            ev = []
            for k in range(len(self.h_times)):
                th, z = int(self.h_times[k]), int(self.h_zones[k])
                c = self.zone_center(z)
                d0 = np.linalg.norm(self._pc_pos[th] - c, axis=1)
                d1 = np.linalg.norm(self._pc_pos[th + L] - c, axis=1)
                d2 = np.linalg.norm(self._pc_pos[min(th + L + 20, self.T)] - c, axis=1)
                S = T.dispatch_set(self, z)
                ev.append(dict(onset=th, zone=z,
                               approach_set=float(np.mean((d0 - d1)[S])),
                               approach_top3=float(np.mean(np.sort(d0 - d1)[-3:])),
                               surge_approach_set=float(np.mean((d1 - d2)[S])),
                               dist_set_at_surge=float(np.mean(d1[S]))))
            return dict(world=int(self.seed_id), episode=int(self.episode) - 1,
                        cr=float(s['cr']), ucr=float(s['surge_cr']), events=ev)

    TrajEnv.__name__ = 'Traj' + Base.__name__
    return TrajEnv


def scripted_rollouts(Base, world_seeds, mode, warmup=1, scored=3):
    """Reference policies on the given worlds: mode in {'heuristic', 'anticipatory', 'reactive'}."""
    Env = make_traj_env(Base)
    recs = []
    for w in world_seeds:
        env = Env('tableV', w, regime='R1b')
        n0 = len(LOG)
        for _ in range(warmup + scored):
            env.reset(); done = False
            while not done:
                vel = T.heuristic_vel(env) if mode == 'heuristic' else T.teacher_vel(env, mode)
                _, _, done = env.step(np.argmin(env.dmat, axis=1), vel, np.ones((env.M, 3)))
        recs += LOG[n0 + warmup:]
        del LOG[n0:]
    return recs


def summarize(recs):
    """Per-world means of a list of episode records -> dict of arrays keyed by metric."""
    worlds = sorted(set(r['world'] for r in recs))
    out = dict(worlds=worlds)
    for key in ('cr', 'ucr'):
        out[key] = [float(np.mean([r[key] for r in recs if r['world'] == w])) for w in worlds]
    for key in ('approach_set', 'approach_top3', 'surge_approach_set', 'dist_set_at_surge'):
        out[key] = [float(np.mean([e[key] for r in recs if r['world'] == w for e in r['events']]))
                    for w in worlds]
    return out
