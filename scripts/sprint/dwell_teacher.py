"""Scripted teacher with adjustable timer dwells. No repository file is changed.

The repository hard-codes the three timer dwells and the two finger ramps as literals in
`FeedbackStackController.action` (cube_pick/mixed_feedback.py:100-101, 133-134, 141).  `DwellCore.action`
is a line-by-line copy of that method in which the five literals are instance attributes; everything else
is identical.  `DwellStackPolicy(ScriptedStackPolicy, DwellCore)` puts `DwellCore` between
`BoxStackController` and `FeedbackStackController` in the method resolution order, so the repository's own
wrappers (`ScriptedStackPolicy.action/select/transition/recover`, `VariedBoxController.action/select`,
`BoxStackController.select`) run unchanged on top of it.

Attributes (defaults = repository behaviour, verified episode by episode in RESULTS.md):
  close_steps          25   controls in `close` before `lift`            (mixed_feedback.py:101)
  close_ramp_steps     15   finger ramp open -> closed inside `close`    (mixed_feedback.py:100)
  release_steps        30   controls in `release` before `retreat`       (mixed_feedback.py:134)
  release_ramp_steps   25   finger ramp closed -> open inside `release`  (mixed_feedback.py:133)
  settle_steps         31   settle age at which the 31-control placement score is first evaluated (:141)
  settle_recheck_until None None = one evaluation at `settle_steps` (repository behaviour).  An integer N >=
                            settle_steps = if the score does not yet contain the placed box, stay in `settle`
                            and evaluate again on every control; the placement is declared failed only if it
                            is still not accepted at settle age N.  The score itself (`env.score()`, 31-control
                            window, cube_pick/support_score.py) is never changed.
"""
import numpy as np

from cube_pick.mixed_feedback import FeedbackStackController
from assignment.training.data.scripted import ScriptedStackPolicy


class DwellCore(FeedbackStackController):
    close_steps = 25
    close_ramp_steps = 15
    release_steps = 30
    release_ramp_steps = 25
    settle_steps = 31
    settle_recheck_until = None
    diag = None            # set to a list to collect read-only diagnostics (never influences the action)

    # ------------------------------------------------------------------ read-only diagnostics
    def _cycle(self):
        d = self.diag
        if d is None:
            return None
        if not d or d[-1].get('closed_cycle') or d[-1]['cursor'] != self.cursor or d[-1]['object'] != self.index:
            d.append(dict(cursor=int(self.cursor), object=int(self.index), close_force=[], close_fspeed=[],
                          release_contacts=[], release_force=[], first_ok=None))
        return d[-1]

    def _placement_ok(self, env):
        return (self.previous_scored | {self.index}).issubset(env.score()['object_indices'])

    # ------------------------------------------------------------------ copy of mixed_feedback.py:65-159
    def action(self, env, t):
        if self.done:
            return None, 'stop'
        if self.phase == 'select':
            self.select(env)
            if self.done:
                return None, 'stop'
        tr = env.privileged()
        i = self.index
        position = tr['object_pose'][i, :3]
        wrist = env.data.qpos[env.qids[:3]]
        fingers = self.open.copy()
        desired = wrist.copy()
        limits = np.array([.010, .010, .008])
        offset = env.rotation@self.center
        self.age += 1
        phase = self.phase
        rec = self._cycle()
        if phase == 'clear':
            desired[2] = self.clearance-offset[2]
            if abs(desired[2]-wrist[2]) < .003:
                self.transition(env, 'approach')
        elif phase == 'approach':
            desired = np.r_[self.source[:2], self.clearance]-offset
            if np.linalg.norm(desired-wrist) < .003:
                self.transition(env, 'descend')
        elif phase == 'descend':
            desired = self.source-offset
            limits[2] = .004
            # Servo compliance and table contact leave a few millimetres of
            # residual error even after the commanded pose has been reached.
            if (np.linalg.norm(desired-wrist) < .006
                    or (self.age >= 40 and np.linalg.norm(desired-env.targets[:3]) < .002)):
                self.transition(env, 'close')
        elif phase == 'close':
            desired = self.source-offset
            fingers = self.open+(self.closed-self.open)*min(1., self.age/self.close_ramp_steps)   # literal 15
            if rec is not None:
                rec['close_force'].append(round(float(tr['object_hand_normal_force'][i].sum()), 2))
                rec['close_fspeed'].append(round(float(np.abs(env.data.qvel[env.vids[3:]]).max()), 3))
            if self.age >= self.close_steps:                                                      # literal 25
                if rec is not None:
                    rec['close_end'] = dict(
                        age=int(self.age), hand_parts=int((tr['object_hand_normal_force'][i] > .05).sum()),
                        finger_travel=float(np.abs(self.closed-self.open).max()),
                        target_gap=float(np.abs(self.closed-env.targets[3:]).max()))
                self.transition(env, 'lift')
        elif phase in ('lift', 'transport', 'lower'):
            fingers = self.closed.copy()
            if phase == 'lift':
                target = np.r_[self.source[:2], self.clearance]
                desired = wrist+target-position
                limits[:] = [.003, .003, .006]
                if position[2] >= self.clearance-.003:
                    self.transition(env, 'transport')
                elif self.age > 70 and position[2] < self.lift_start+.02:
                    self.transition(env, 'failed_grasp')
            elif phase == 'transport':
                desired = wrist+np.r_[self.goal, self.clearance]-position
                limits[:] = [.005, .005, .003]
                if np.linalg.norm(position[:2]-self.goal) < .002 and abs(position[2]-self.clearance) < .004:
                    self.transition(env, 'lower')
            else:
                if self.support is not None:
                    self.goal = tr['object_pose'][self.support, :2].copy()
                    self.support_height = tr['object_bounds'][self.support, 1, 2]
                gap = tr['object_bounds'][i, 0, 2]-self.support_height
                desired[:2] = wrist[:2]+.6*(self.goal-position[:2])
                desired[2] = wrist[2]-max(.0002, min(.002, gap*.4))
                limits[:] = [.0015, .0015, .002]
                touching = (tr['object_contacts'][i, self.support] > 0 if self.support is not None
                            else tr['object_table_contacts'][i] > 0)
                if touching:
                    self.release_wrist = wrist.copy()
                    self.transition(env, 'release')
        elif phase == 'release':
            desired = self.release_wrist.copy()
            fingers = self.closed+(self.open-self.closed)*min(1., self.age/self.release_ramp_steps)  # literal 25
            if rec is not None:
                rec['release_contacts'].append(int(tr['object_hand_contacts'][i]))
                rec['release_force'].append(round(float(tr['object_hand_normal_force'][i].sum()), 2))
            if self.age >= self.release_steps:                                                       # literal 30
                if rec is not None:
                    rec['release_end'] = dict(age=int(self.age),
                                              target_gap=float(np.abs(self.open-env.targets[3:]).max()))
                self.transition(env, 'retreat')
        elif phase in ('retreat', 'failed_grasp'):
            desired[2] = self.clearance-offset[2]+.04
            if rec is not None and phase == 'retreat' and rec['first_ok'] is None and self._placement_ok(env):
                rec['first_ok'] = ['retreat', int(self.age)]
            if abs(desired[2]-wrist[2]) < .004 or self.age >= 70:
                if rec is not None:
                    rows = list(env.history)
                    free = 0
                    for row in reversed(rows):
                        if row['object_hand_contacts'].any():
                            break
                        free += 1
                    rec['settle_start'] = dict(from_phase=phase, age=int(self.age), hands_free_rows=free)
                self.transition(env, 'settle')
        elif phase == 'settle':
            if rec is not None and rec['first_ok'] is None and 'release_end' in rec and self._placement_ok(env):
                rec['first_ok'] = ['settle', int(self.age)]
            if self.age >= self.settle_steps:                                                        # literal 31
                score = env.score()
                ok = (self.previous_scored | {i}).issubset(score['object_indices'])
                limit = self.settle_steps if self.settle_recheck_until is None else self.settle_recheck_until
                if ok or self.age >= limit:
                    self.events.append(dict(step=env.elapsed_steps, object_index=i, phase='placement_result',
                                            settle_age=int(self.age), **score))
                    if rec is not None:
                        rec['settle_end'] = dict(age=int(self.age), ok=bool(ok))
                        rec['closed_cycle'] = True
                    if not ok:
                        self.done = True
                        self.transition(env, 'stop', reason='placement_not_stable')
                    else:
                        self.cursor += 1
                        self.transition(env, 'select')
        if phase == 'transport':
            self.contact_loss_steps = (self.contact_loss_steps+1
                                       if tr['object_hand_contacts'][i] == 0 else 0)
            if self.contact_loss_steps >= 5 or tr['object_ground_contacts'][i] > 0:
                self.transition(env, 'failed_grasp', reason='lost_object')
        if self.age > 180 and self.phase not in ('settle', 'failed_grasp'):
            self.transition(env, 'failed_grasp', reason='phase_timeout')
        delta = np.clip(desired-env.targets[:3], -limits, limits)
        action = np.r_[delta/env.action_scale[:3], (fingers-env.targets[3:])/env.action_scale[3:]]
        return np.clip(action, -1, 1).astype(np.float32), f'object_{i}/{phase}'


class DwellStackPolicy(ScriptedStackPolicy, DwellCore):
    """The collector's teacher with adjustable dwells; construct exactly like ScriptedStackPolicy."""


_MRO = [c.__name__ for c in DwellStackPolicy.__mro__]
assert _MRO == ['DwellStackPolicy', 'ScriptedStackPolicy', 'VariedBoxController', 'BoxStackController',
                'DwellCore', 'FeedbackStackController', 'object'], _MRO

DWELL_ATTRIBUTES = ('close_steps', 'close_ramp_steps', 'release_steps', 'release_ramp_steps',
                    'settle_steps', 'settle_recheck_until')


def make_teacher(env, scene, dwell=None, variation=None, policy_seed=0, diag=False):
    """Collector settings (scripts/collect_better_scripted.py:80-81) plus the dwell attributes in `dwell`."""
    teacher = DwellStackPolicy(env, seed=scene, recovery=True, image_imitable=True,
                               common_open_edge=55, common_grip_edge=None,
                               variation=variation, policy_seed=policy_seed)
    for key, value in (dwell or {}).items():
        if key not in DWELL_ATTRIBUTES:
            raise KeyError(key)
        setattr(teacher, key, value)
    if diag:
        teacher.diag = []
    return teacher
