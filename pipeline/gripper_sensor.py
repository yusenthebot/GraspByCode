"""Simulated SDK feedback packets; signed/quantized protocol, assumed noise and delay."""
from collections import deque

import numpy as np


PROFILE = dict(id='signed_cached_v1', period_s=.01, delay_s=.01,
    width_quantum_m=1e-6, effort_quantum_sdk=.001,
    width_bias_sd_m=.0001, width_noise_sd_m=.00002, effort_noise_sd_sdk=.003,
    protocol='Signed effort and width quantization verified in local SDK codec',
    assumptions='Cadence/delay/width noise/bias not identified; effort noise approximates four stationary log windows',
    effort_conversion='Signed actuator force / native N_PER_NM=40; not calibrated fingertip force')


class GripperFeedback:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 49979687)
        self.bias = self.rng.normal(0., PROFILE['width_bias_sd_m'])
        self.pending = deque()
        self.packet = None
        self.next_sample = 0.
        self.last_t = -np.inf

    def advance(self, t, width, effort):
        if not np.isfinite([t, width, effort]).all() or t < self.last_t:
            raise ValueError('Invalid gripper sensor state or reversed clock')
        self.last_t = t
        if t + 1e-9 >= self.next_sample:
            width = np.rint((width + self.bias + self.rng.normal(0., PROFILE['width_noise_sd_m'])) / 1e-6) * 1e-6
            effort = np.rint((effort + self.rng.normal(0., PROFILE['effort_noise_sd_sdk'])) / .001) * .001
            ready = t + PROFILE['delay_s']
            if self.packet is None:  # Warm initial cache after reset, before any task command.
                self.packet = (t, t, width, effort)
            else:
                self.pending.append((t, ready, width, effort))
            self.next_sample = t + PROFILE['period_s']
        while self.pending and self.pending[0][1] <= t + 1e-9:
            self.packet = self.pending.popleft()


def install(sg):
    base_world, base_arm = sg.NS.World, sg.SimArm

    class World(base_world):
        def __init__(self, seed, *args, **kwargs):
            super().__init__(seed, *args, **kwargs)
            self.gripper_sensor = GripperFeedback(seed)
            self.gripper_sensor.advance(self.t, self.width(), self.d.actuator_force[7] / sg.NS.N_PER_NM)

        def step(self):
            super().step()
            if hasattr(self, 'gripper_sensor'):
                self.gripper_sensor.advance(self.t, self.width(), self.d.actuator_force[7] / sg.NS.N_PER_NM)

    class Arm(base_arm):
        def gripper_m(self):
            return self.w.gripper_sensor.packet[2]

        def gripper_effort(self):
            return self.w.gripper_sensor.packet[3]

        def gripper_times(self):
            capture, ready = self.w.gripper_sensor.packet[:2]
            return self.t0 + capture, self.t0 + ready

    sg.NS.World, sg.SimArm = World, Arm
    return dict(PROFILE)
