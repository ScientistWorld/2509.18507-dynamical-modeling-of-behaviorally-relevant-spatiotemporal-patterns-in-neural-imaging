"""Hidden generative world for the SBIND-style neural-imaging benchmark.

This module lives only in eval/test/. It is the single source of the procedural
world: the static spatial layout (derived from WORLD_SEED), the per-trial
dynamics, the standardisation constants and the 8-bit quantisation used for the
recorded movies. The visible training/validation file data/sbind_world.npz was
written by build_data.py from this module; the hidden test sequences are
generated in memory from TEST_SEED at test time and never written to disk.

Layout (x = columns, y = rows, both in [-1, 1]; y = -1 is the anterior edge):
  * 8 smooth global modes with damped-oscillator dynamics (large variance,
    behaviourally irrelevant).
  * Travelling blobs that cross the field at random headings/speeds
    (behaviourally irrelevant, predictable only by tracking motion).
  * Two long-range pairs: the rectified amplitude of a source spot drives a
    target spot on the opposite side of the field one frame later
    (behaviourally irrelevant).
  * Three motor areas: a small spot whose position within the area encodes a
    behavioural variable, with a slowly varying multiplicative gain.
  * A trial structure: an early lateral visual cue encodes a binary choice; a
    weak, sign-randomised oriented texture in a central area carries the choice
    through the delay; an auditory go cue precedes a response whose direction is
    shown weakly in a fourth motor area and recorded as behaviour.
  * White and spatially smooth observation noise.
Behaviour (4 dims): the three motor positions and the choice response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WORLD_SEED = 918_250_7
TRAIN_SEED = 41_001
VAL_SEED = 41_002
CAL_SEED = 41_003
TEST_SEED = 77_314_159

H = W = 64
T = 48
NZ = 4
QUANT_LO = -4.0
QUANT_HI = 4.0
CONSTANTS_PATH = Path(__file__).resolve().parent / "world_constants.json"

GRID = (np.arange(H, dtype=np.float64) + 0.5) / H * 2.0 - 1.0
ABS_MEAN = float(np.sqrt(2.0 / np.pi))  # E|p| for p ~ N(0, 1)


def _g1(center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((GRID - center) / sigma) ** 2)


def blob(cx: float, cy: float, sx: float, sy: float | None = None) -> np.ndarray:
    sy = sx if sy is None else sy
    return np.outer(_g1(cy, sy), _g1(cx, sx))


def _ar2_coeffs(r: float, period: float) -> tuple[float, float, float]:
    """AR(2) with complex poles r*exp(+-i*2pi/period); innovation std for unit variance."""
    w = 2.0 * np.pi / period
    a1 = 2.0 * r * np.cos(w)
    a2 = -r * r
    var_unit = (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2))
    return a1, a2, float(1.0 / np.sqrt(var_unit))


@dataclass
class WorldConfig:
    n_global: int = 8
    global_total_amp: float = 0.50
    wave_amp: float = 1.8
    wave_spawn_prob: float = 0.20
    lr_phi: float = 0.30
    lr_source_amp: float = 1.4
    lr_target_amp: float = 1.3
    lr_target_noise: float = 0.25
    motor_amp: float = 1.6
    motor_gain_sd: float = 0.45
    motor_disp: float = 0.15
    motor_sigma: float = 0.065
    cue_amp: float = 2.0
    delay_amp: float = 0.9
    go_amp: float = 1.8
    resp_amp: float = 0.8
    white_noise: float = 0.28
    smooth_noise: float = 0.15
    smooth_noise_px: float = 1.5
    behavior_noise: float = 0.05


class World:
    def __init__(self, config: WorldConfig | None = None, seed: int = WORLD_SEED):
        self.cfg = config or WorldConfig()
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        # Global smooth modes.
        fields = []
        for _ in range(cfg.n_global):
            f = np.zeros((H, W))
            for _ in range(3):
                cx, cy = rng.uniform(-0.9, 0.9, size=2)
                s = rng.uniform(0.25, 0.6)
                f += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * blob(cx, cy, s)
            f -= f.mean()
            f /= np.sqrt(np.mean(f ** 2))
            fields.append(f)
        self.global_fields = np.stack(fields)
        amps = 0.82 ** np.arange(cfg.n_global)
        self.global_amp = cfg.global_total_amp * amps / np.sqrt(np.sum(amps ** 2))
        radii = rng.uniform(0.88, 0.97, size=cfg.n_global)
        periods = rng.uniform(5.0, 22.0, size=cfg.n_global)
        self.global_ar = np.array([_ar2_coeffs(r, p) for r, p in zip(radii, periods)])
        # Long-range pairs (source -> target on the far side of the field).
        self.lr_source = np.stack([blob(-0.72, 0.25, 0.09), blob(0.75, 0.55, 0.09)])
        self.lr_target = np.stack([blob(0.68, -0.70, 0.13, 0.07), blob(-0.78, -0.62, 0.07, 0.13)])
        # Motor areas: centre, displacement direction, AR(2) period.
        self.motor_centers = np.array([[-0.42, -0.42], [0.05, -0.55], [0.40, -0.30]])
        dirs = np.array([[0.8, 0.6], [0.0, 1.0], [0.6, -0.8]])
        self.motor_dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        self.motor_ar = np.array([_ar2_coeffs(0.90, p) for p in (11.0, 14.0, 17.0)])
        # Choice system.
        self.cue_fields = np.stack([blob(-0.42, 0.72, 0.10), blob(0.42, 0.72, 0.10)])
        env = blob(0.0, 0.05, 0.12)
        k = 2.0 * np.pi / 0.2
        xx = np.tile(GRID[None, :], (H, 1))
        yy = np.tile(GRID[:, None], (1, W))
        self.delay_fields = np.stack([env * np.cos(k * xx), env * np.cos(k * yy)])
        self.go_field = blob(0.88, 0.05, 0.08)
        self.resp_center = np.array([-0.10, -0.86])
        # Smooth-noise transfer function.
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.rfftfreq(W)[None, :]
        tf = np.exp(-2.0 * (np.pi ** 2) * (cfg.smooth_noise_px ** 2) * (fx ** 2 + fy ** 2))
        kernel = np.fft.irfft2(tf, s=(H, W))
        self.noise_tf = tf / np.sqrt(np.sum(kernel ** 2))  # unit-variance smoothed white noise
        # Region masks (used by the long-range metric).
        tgt = self.lr_target.max(axis=0)
        self.longrange_mask = tgt > 0.25

    # ------------------------------------------------------------------
    def _smooth_noise(self, rng: np.random.Generator) -> np.ndarray:
        white = rng.standard_normal((H, W))
        out = np.fft.irfft2(np.fft.rfft2(white) * self.noise_tf, s=(H, W))
        return out

    @staticmethod
    def _resp_profile(tau: int) -> float:
        if 0 <= tau <= 11:
            return float(np.sin(np.pi * (tau + 1) / 13.0))
        return 0.0

    def generate(self, seed: int, n: int, t_len: int = T, oracle: bool = False):
        """Raw (unstandardised) movies [n,T,H,W], behaviour [n,T,NZ] and optional
        plug-in one-step oracle predictions (frame t given the true state at t-1)."""
        cfg = self.cfg
        images = np.zeros((n, t_len, H, W), dtype=np.float32)
        behavior = np.zeros((n, t_len, NZ), dtype=np.float32)
        o_img = np.zeros((n, t_len, H, W), dtype=np.float32) if oracle else None
        o_beh = np.zeros((n, t_len, NZ), dtype=np.float32) if oracle else None
        gh_x, gh_w = np.polynomial.hermite_e.hermegauss(9)
        gh_w = gh_w / gh_w.sum()
        for i in range(n):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            self._one(rng, t_len, images[i], behavior[i],
                      None if o_img is None else o_img[i], None if o_beh is None else o_beh[i], gh_x, gh_w)
        if oracle:
            return images, behavior, o_img, o_beh
        return images, behavior

    def _one(self, rng, t_len, img_out, beh_out, o_img, o_beh, gh_x, gh_w):
        cfg = self.cfg
        G = cfg.n_global
        burn = 60
        # --- global modes (AR(2)) ---
        u = np.zeros((burn + t_len + 2, G))
        a1, a2, sd = self.global_ar[:, 0], self.global_ar[:, 1], self.global_ar[:, 2]
        eps = rng.standard_normal((burn + t_len + 2, G))
        for t in range(2, burn + t_len + 2):
            u[t] = a1 * u[t - 1] + a2 * u[t - 2] + sd * eps[t]
        u = u[burn:]  # u[0], u[1] precede frame 0; frame t shows u[t + 2]
        # --- long-range sources ---
        p = np.zeros((burn + t_len + 1, 2))
        pe = rng.standard_normal((burn + t_len + 1, 2))
        for t in range(1, burn + t_len + 1):
            p[t] = cfg.lr_phi * p[t - 1] + np.sqrt(1.0 - cfg.lr_phi ** 2) * pe[t]
        p = p[burn:]  # p[0] = one step before frame 0
        q_noise = rng.standard_normal((t_len, 2))
        # --- motor AR(2) + gain AR(1) ---
        m = np.zeros((burn + t_len + 2, 3))
        me = rng.standard_normal((burn + t_len + 2, 3))
        ma1, ma2, msd = self.motor_ar[:, 0], self.motor_ar[:, 1], self.motor_ar[:, 2]
        for t in range(2, burn + t_len + 2):
            m[t] = ma1 * m[t - 1] + ma2 * m[t - 2] + msd * me[t]
        m = m[burn + 2 - 2:]  # m[0], m[1] precede frame 0; frame t uses m[t + 2]
        eta_m = np.zeros((burn + t_len + 1, 3))
        ee = rng.standard_normal((burn + t_len + 1, 3))
        for t in range(1, burn + t_len + 1):
            eta_m[t] = 0.85 * eta_m[t - 1] + np.sqrt(1 - 0.85 ** 2) * ee[t]
        eta_m = eta_m[burn:]  # eta_m[0] precedes frame 0; frame t uses eta_m[t+1]
        # --- trial structure ---
        choice = rng.choice([-1, 1])
        sign = rng.choice([-1.0, 1.0])
        t_cue = int(rng.integers(3, 9))
        t_resp = int(rng.integers(22, 33))
        t_go = t_resp - 2
        # --- travelling waves ---
        waves = []  # each: [x, y, vx, vy, amp, sigma]

        def spawn():
            ang = rng.uniform(-np.pi, np.pi)
            x0, y0 = 1.15 * np.cos(ang), 1.15 * np.sin(ang)
            head = np.arctan2(-y0, -x0) + rng.normal(0.0, 0.5)
            spd = rng.uniform(0.05, 0.085)
            return [x0, y0, spd * np.cos(head), spd * np.sin(head),
                    rng.uniform(0.9, 1.5) * cfg.wave_amp / 1.2, rng.uniform(0.10, 0.16)]

        for _ in range(30):
            waves = [[w[0] + w[2], w[1] + w[3]] + w[2:] for w in waves]
            waves = [w for w in waves if w[0] ** 2 + w[1] ** 2 < 1.5 ** 2]
            if rng.uniform() < cfg.wave_spawn_prob:
                waves.append(spawn())
        noise_white = rng.standard_normal((t_len, H, W)) * cfg.white_noise
        beh_noise = rng.standard_normal((t_len, NZ)) * cfg.behavior_noise

        for t in range(t_len):
            # waves move then may spawn (spawned waves are unpredictable)
            prev_waves = [list(w) for w in waves]
            waves = [[w[0] + w[2], w[1] + w[3]] + w[2:] for w in waves]
            waves = [w for w in waves if w[0] ** 2 + w[1] ** 2 < 1.5 ** 2]
            if rng.uniform() < cfg.wave_spawn_prob:
                waves.append(spawn())
            frame = np.tensordot(self.global_amp * u[t + 2], self.global_fields, axes=1)
            for w in waves:
                frame += w[4] * blob(w[0], w[1], w[5])
            # long-range pairs: source shows p[t+1]; target shows f(p[t])
            q = 1.7 * (np.abs(p[t]) - ABS_MEAN) + cfg.lr_target_noise * q_noise[t]
            frame += cfg.lr_source_amp * np.tensordot(p[t + 1], self.lr_source, axes=1)
            frame += cfg.lr_target_amp * np.tensordot(q, self.lr_target, axes=1)
            # motor areas
            s = np.tanh(0.9 * m[t + 2])
            gain = cfg.motor_amp * np.exp(cfg.motor_gain_sd * eta_m[t + 1] - 0.5 * cfg.motor_gain_sd ** 2)
            for a in range(3):
                c = self.motor_centers[a] + cfg.motor_disp * s[a] * self.motor_dirs[a]
                frame += gain[a] * blob(c[0], c[1], cfg.motor_sigma)
            # trial structure
            cidx = 0 if choice < 0 else 1
            if t == t_cue:
                frame += cfg.cue_amp * self.cue_fields[cidx]
            elif t == t_cue + 1:
                frame += 0.6 * cfg.cue_amp * self.cue_fields[cidx]
            delay_g = self._delay_gain(t, t_cue, t_resp)
            if delay_g:
                frame += cfg.delay_amp * sign * delay_g * self.delay_fields[cidx]
            if t == t_go:
                frame += cfg.go_amp * self.go_field
            h = self._resp_profile(t - t_resp)
            if h:
                rc = self.resp_center + np.array([0.13 * choice, 0.0])
                frame += cfg.resp_amp * h * blob(rc[0], rc[1], 0.07)
            frame += noise_white[t] + cfg.smooth_noise * self._smooth_noise(rng)
            img_out[t] = frame
            beh_out[t, :3] = s
            beh_out[t, 3] = choice * h
            beh_out[t] += beh_noise[t]

            if o_img is not None:
                # Plug-in expectation of frame t given the true state up to t-1.
                ex = np.tensordot(self.global_amp * (a1 * u[t + 1] + a2 * u[t]), self.global_fields, axes=1)
                for w in prev_waves:
                    nx, ny = w[0] + w[2], w[1] + w[3]
                    if nx ** 2 + ny ** 2 < 1.5 ** 2:
                        ex += w[4] * blob(nx, ny, w[5])
                ex += cfg.lr_source_amp * np.tensordot(cfg.lr_phi * p[t], self.lr_source, axes=1)
                ex += cfg.lr_target_amp * np.tensordot(1.7 * (np.abs(p[t]) - ABS_MEAN), self.lr_target, axes=1)
                m_mean = ma1 * m[t + 1] + ma2 * m[t]
                gsd = cfg.motor_gain_sd
                gain_mean = cfg.motor_amp * np.exp(gsd * 0.85 * eta_m[t] + 0.5 * gsd ** 2 * (1 - 0.85 ** 2)
                                                   - 0.5 * gsd ** 2)
                s_exp = np.zeros(3)
                for a in range(3):
                    vals = np.tanh(0.9 * (m_mean[a] + msd[a] * gh_x))
                    s_exp[a] = float(np.sum(gh_w * vals))
                    img_a = np.zeros((H, W))
                    for xv, wv in zip(gh_x, gh_w):
                        sv = np.tanh(0.9 * (m_mean[a] + msd[a] * xv))
                        c = self.motor_centers[a] + cfg.motor_disp * sv * self.motor_dirs[a]
                        img_a += wv * blob(c[0], c[1], cfg.motor_sigma)
                    ex += gain_mean[a] * img_a
                known_go = t - 1 >= t_go
                known_cue = t - 1 >= t_cue
                if t == t_cue + 1 and known_cue:
                    ex += 0.6 * cfg.cue_amp * self.cue_fields[cidx]
                if delay_g and known_cue:
                    ex += cfg.delay_amp * sign * delay_g * self.delay_fields[cidx]
                if h and known_go:
                    rc = self.resp_center + np.array([0.13 * choice, 0.0])
                    ex += cfg.resp_amp * h * blob(rc[0], rc[1], 0.07)
                o_img[t] = ex
                o_beh[t, :3] = s_exp
                o_beh[t, 3] = choice * h if known_go else 0.0

    @staticmethod
    def _delay_gain(t: int, t_cue: int, t_resp: int) -> float:
        start, stop = t_cue + 2, t_resp + 8
        if start <= t <= stop:
            return float(0.6 + 0.4 * min(1.0, (t - start) / max(1, t_resp - start)))
        return 0.0


# ----------------------------------------------------------------------
# Standardisation / quantisation shared by the visible data and the hidden test.

def compute_constants(world: World, n: int = 96) -> dict:
    imgs, beh = world.generate(CAL_SEED, n)
    return {
        "image_mean": float(imgs.mean()),
        "image_std": float(imgs.std()),
        "behavior_mean": [float(v) for v in beh.reshape(-1, NZ).mean(axis=0)],
        "behavior_std": [float(v) for v in beh.reshape(-1, NZ).std(axis=0)],
    }


def load_constants(world: World) -> dict:
    if CONSTANTS_PATH.exists():
        return json.loads(CONSTANTS_PATH.read_text())
    return compute_constants(world)


def quantize(images_std: np.ndarray) -> np.ndarray:
    q = np.round((np.clip(images_std, QUANT_LO, QUANT_HI) - QUANT_LO) / (QUANT_HI - QUANT_LO) * 255.0)
    return q.astype(np.uint8)


def dequantize(q: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * np.float32((QUANT_HI - QUANT_LO) / 255.0) + np.float32(QUANT_LO)).astype(np.float32)


def make_split(world: World, seed: int, n: int, constants: dict, oracle: bool = False):
    """Recorded (quantised, standardised) movies and standardised behaviour."""
    out = world.generate(seed, n, oracle=oracle)
    imgs, beh = out[0], out[1]
    mu, sd = constants["image_mean"], constants["image_std"]
    bm = np.asarray(constants["behavior_mean"], dtype=np.float32)
    bs = np.asarray(constants["behavior_std"], dtype=np.float32)
    q = quantize((imgs - mu) / sd)
    res = {"images_q": q, "images": dequantize(q), "behavior": ((beh - bm) / bs).astype(np.float32)}
    if oracle:
        res["oracle_images"] = ((out[2] - mu) / sd).astype(np.float32)
        res["oracle_behavior"] = ((out[3] - bm) / bs).astype(np.float32)
    return res
