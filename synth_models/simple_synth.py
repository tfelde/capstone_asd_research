# -*- coding: utf-8 -*-
"""
Improved simple standalone synth for fast patch-to-audio generation.

Design goals:
- Keep a class-based patch/render API similar to the earlier SimpleSynth.
- Add explicit note_duration so the amp envelope responds to key length.
- Use sonically recognizable subtractive-synth modules.
- Avoid expensive per-sample Python loops in the main signal path.
- Bypass effects when their mix is effectively zero.

Note that the PARAM_RANGES defined for each parameter are not the full range
that is usable, but the range that makes sense in our research, where the
point is to get audio that lasts no more than about 2 seconds.
"""

import operator
import numpy as np
from scipy.signal import lfilter

try:
    import sounddevice as sd
except ImportError:
    sd = None


_OPERATOR_MAP = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _clip01(x):
    return float(np.clip(float(x), 0.0, 1.0))


def _exp_map(u, lo_hz, hi_hz):
    u = _clip01(u)
    return float(lo_hz * ((hi_hz / lo_hz) ** u))


def _as_float32(audio):
    return np.asarray(audio, dtype=np.float32)


def _echo_sum(audio, delay_samples, feedback, first_gain=1.0, min_gain=1e-4):
    audio = _as_float32(audio)
    n = len(audio)
    delay_samples = int(delay_samples)

    wet = np.zeros(n, dtype=np.float32)
    if delay_samples <= 0 or delay_samples >= n:
        return wet

    feedback = float(np.clip(feedback, -0.95, 0.95))
    gain = float(first_gain)
    offset = delay_samples

    while offset < n and abs(gain) >= min_gain:
        wet[offset:] += gain * audio[:n - offset]
        gain *= feedback
        offset += delay_samples

    return wet


def _allpass_diffuse(audio, delay_samples, feedback):
    audio = _as_float32(audio)
    d = int(delay_samples)
    g = float(feedback)

    if not 1 <= d < len(audio):
        raise ValueError("Invalid all-pass delay.")

    initial = -g * audio.copy()
    initial[d:] += audio[:-d]

    output = initial + _echo_sum(
        initial,
        d,
        g,
        first_gain=g
    )

    return output.astype(np.float32)


class SynthModule:
    PARAM_DEFAULTS = {}
    PARAM_RANGES = {}

    def __call__(self, audio, patch, synth):
        raise NotImplementedError


class OscillatorBank(SynthModule):
    PARAM_DEFAULTS = {
        "osc_shape": 0.55,
        "osc_pulse_width": 0.5,
        "osc_sub_mix": 0.0,
        "osc_detune": 0.0,
    }

    PARAM_RANGES = {
        "osc_shape": (0.0, 1.0),
        "osc_pulse_width": (0.0, 1.0),
        "osc_sub_mix": (0.0, 0.4),
        "osc_detune": (0.0, 1.0),
    }

    @staticmethod
    def _waveform(phase, shape, pulse_width):
        sine = np.sin(2.0 * np.pi * phase)
        triangle = 4.0 * np.abs(phase - 0.5) - 1.0
        saw = 2.0 * phase - 1.0
        pulse = np.where(phase < pulse_width, 1.0, -1.0)

        shape = _clip01(shape)

        # shapes between 0 and 1/3 are a blend of sine and triangle
        if shape < 1.0 / 3.0:
            t = shape * 3.0
            return (1.0 - t) * sine + t * triangle

        # shapes between 1/3 and 2/3 are a blend of triangle and saw
        if shape < 2.0 / 3.0:
            t = (shape - 1.0 / 3.0) * 3.0
            return (1.0 - t) * triangle + t * saw

        # shapes between 2/3 and 1 are a blend of saw and pulse
        t = (shape - 2.0 / 3.0) * 3.0
        return (1.0 - t) * saw + t * pulse

    def __call__(self, audio, patch, synth):
        shape = patch.get("osc_shape", self.PARAM_DEFAULTS["osc_shape"])
        pulse_width = patch.get("osc_pulse_width", self.PARAM_DEFAULTS["osc_pulse_width"])
        sub_mix = patch.get("osc_sub_mix", self.PARAM_DEFAULTS["osc_sub_mix"])
        detune = patch.get("osc_detune", self.PARAM_DEFAULTS["osc_detune"])

        # The pulse width parameterization was changed to eliminate symmetry
        # when used with a pure square wave.
        # pulse_width = 0.08 + 0.84 * _clip01(pulse_width)
        pulse_width = 0.08 + 0.42 * _clip01(pulse_width)
        sub_mix = _clip01(sub_mix)

        cents = 12.0 * _clip01(detune)
        detune_ratio = 2.0 ** (cents / 1200.0)

        f1 = float(synth.current_frequency)
        f2 = f1 * detune_ratio
        sub_f = 0.5 * f1

        phase1 = (f1 * synth.time) % 1.0
        phase2 = (f2 * synth.time) % 1.0
        phase_sub = (sub_f * synth.time) % 1.0

        main1 = self._waveform(phase1, shape, pulse_width)
        main2 = self._waveform(phase2, shape, pulse_width)

        detune_mix = 0.35 * _clip01(detune)
        main = (1.0 - detune_mix) * main1 + detune_mix * main2

        sub = np.sin(2.0 * np.pi * phase_sub)
        out = (1.0 - sub_mix) * main + sub_mix * sub

        return (0.55 * out).astype(np.float32)


class BiquadLowPass(SynthModule):
    PARAM_DEFAULTS = {
        "filter_cutoff": 0.75,
        "filter_resonance": 0.0,
    }

    PARAM_RANGES = {
        "filter_cutoff": (0.15, 1.0),
        "filter_resonance": (0.0, 1.0),
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("BiquadLowPass requires an input signal.")

        cutoff = patch.get("filter_cutoff", self.PARAM_DEFAULTS["filter_cutoff"])
        resonance = patch.get("filter_resonance", self.PARAM_DEFAULTS["filter_resonance"])

        sr = float(synth.sample_rate)
        nyquist_safe = min(18000.0, 0.45 * sr)
        cutoff_hz = _exp_map(cutoff, 60.0, nyquist_safe)

        q = 0.55 + 8.0 * (_clip01(resonance) ** 2)
        omega = 2.0 * np.pi * cutoff_hz / sr
        sin_omega = np.sin(omega)
        cos_omega = np.cos(omega)
        alpha = sin_omega / (2.0 * q)

        b0 = (1.0 - cos_omega) / 2.0
        b1 = 1.0 - cos_omega
        b2 = (1.0 - cos_omega) / 2.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_omega
        a2 = 1.0 - alpha

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)

        return lfilter(b, a, audio).astype(np.float32)


class SoftClip(SynthModule):
    PARAM_DEFAULTS = {
        "distortion_amt": 0.0,
    }

    PARAM_RANGES = {
        "distortion_amt": (0.0, 1.0),
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("SoftClip requires an input signal.")

        amount = _clip01(patch.get("distortion_amt", self.PARAM_DEFAULTS["distortion_amt"]))
        if amount <= 1e-6:
            return _as_float32(audio)

        drive = 1.0 + 18.0 * (amount ** 2)
        normalizer = np.tanh(drive)

        return (np.tanh(drive * audio) / max(normalizer, 1e-8)).astype(np.float32)


class AmpEnvelope(SynthModule):
    PARAM_DEFAULTS = {
        "amp_env_attack": 0.01,
        "amp_env_decay": 0.12,
        "amp_env_sustain": 0.75,
        "amp_env_release": 0.20,
    }

   # larger values of attack and release make sense, but can make the 
   # rendered audio too long
    PARAM_RANGES = {
        "amp_env_attack": (0.001, 0.4),
        "amp_env_decay": (0.005, 1.2),
        "amp_env_sustain": (0.0, 1.0),
        "amp_env_release": (0.005, 0.6),
    }

    def _make_adsr(self, patch, synth):
        sr = synth.sample_rate
        n = synth.n_samples

        attack = max(0.0, float(patch.get("amp_env_attack", self.PARAM_DEFAULTS["amp_env_attack"])))
        decay = max(0.0, float(patch.get("amp_env_decay", self.PARAM_DEFAULTS["amp_env_decay"])))
        sustain = _clip01(patch.get("amp_env_sustain", self.PARAM_DEFAULTS["amp_env_sustain"]))
        release = max(0.0, float(patch.get("amp_env_release", self.PARAM_DEFAULTS["amp_env_release"])))

        note_samples = int(round(float(synth.current_note_duration) * sr))
        note_samples = int(np.clip(note_samples, 0, n))

        attack_samples = int(round(attack * sr))
        decay_samples = int(round(decay * sr))
        release_samples = int(round(release * sr))

        env = np.zeros(n, dtype=np.float32)

        if note_samples <= 0:
            return env

        pos = 0

        if attack_samples > 0:
            seg_len = min(attack_samples, note_samples)
            attack_fraction = np.arange(seg_len, dtype=np.float32) / float(attack_samples)
            env[:seg_len] = np.clip(attack_fraction, 0.0, 1.0)
            pos = seg_len

            if pos < attack_samples:
                release_start_level = float(env[max(0, note_samples - 1)])
                return self._apply_release(env, note_samples, release_samples, release_start_level)
        else:
            pos = 0

        if pos < note_samples:
            if decay_samples > 0:
                seg_len = min(decay_samples, note_samples - pos)
                decay_fraction = np.arange(seg_len, dtype=np.float32) / float(decay_samples)
                env[pos:pos + seg_len] = 1.0 + (sustain - 1.0) * decay_fraction
                pos += seg_len
            else:
                env[pos:note_samples] = sustain
                pos = note_samples

        if pos < note_samples:
            env[pos:note_samples] = sustain

        release_start_level = float(env[max(0, note_samples - 1)])
        return self._apply_release(env, note_samples, release_samples, release_start_level)

    @staticmethod
    def _apply_release(env, note_samples, release_samples, start_level):
        n = len(env)

        if note_samples >= n or release_samples <= 0 or start_level <= 0.0:
            return env

        release_len = min(release_samples, n - note_samples)
        env[note_samples:note_samples + release_len] = np.linspace(
            start_level,
            0.0,
            release_len,
            endpoint=False,
            dtype=np.float32,
        )

        return env

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("AmpEnvelope requires an input signal.")

        env = self._make_adsr(patch, synth)
        return (audio * env).astype(np.float32)


class LightChorus(SynthModule):
    PARAM_DEFAULTS = {
        "chorus_rate": 0.05,
        "chorus_depth": 0.25,
        "chorus_mix": 0.0,
    }

    PARAM_RANGES = {
        "chorus_rate": (0.0, 1.0),
        "chorus_depth": (0.0, 1.0),
        "chorus_mix": (0.0, 1.0),
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("LightChorus requires an input signal.")

        mix = _clip01(patch.get("chorus_mix", self.PARAM_DEFAULTS["chorus_mix"]))
        if mix <= 1e-6:
            return _as_float32(audio)

        rate = _clip01(patch.get("chorus_rate", self.PARAM_DEFAULTS["chorus_rate"]))
        depth = _clip01(patch.get("chorus_depth", self.PARAM_DEFAULTS["chorus_depth"]))

        rate_hz = 0.10 + 4.90 * rate
        base_delay_sec = 0.012
        depth_sec = 0.001 + 0.009 * depth

        lfo = np.sin(2.0 * np.pi * rate_hz * synth.time)
        delay_samples = synth.sample_rate * (base_delay_sec + depth_sec * (0.5 + 0.5 * lfo))

        t = np.arange(len(audio), dtype=np.float32)
        delayed_index = np.clip(t - delay_samples.astype(np.float32), 0.0, float(len(audio) - 1))
        wet = np.interp(delayed_index, t, audio).astype(np.float32)

        return ((1.0 - mix) * audio + mix * wet).astype(np.float32)


class FeedbackDelay(SynthModule):
    PARAM_DEFAULTS = {
        "delay_time": 0.25,
        "delay_feed": 0.25,
        "delay_mix": 0.0,
    }

    PARAM_RANGES = {
        "delay_time": (0.0, 1.0),
        "delay_feed": (0.0, 0.75),
        "delay_mix":  (0.0, 0.5),  # larger values lead to long rendered audio
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("FeedbackDelay requires an input signal.")

        audio = _as_float32(audio)

        mix = _clip01(patch.get("delay_mix", self.PARAM_DEFAULTS["delay_mix"]))
        if mix <= 1e-6:
            return audio

        delay_time = _clip01(patch.get("delay_time", self.PARAM_DEFAULTS["delay_time"]))
        delay_feed = _clip01(patch.get("delay_feed", self.PARAM_DEFAULTS["delay_feed"]))

        delay_ms = 40.0 + 560.0 * delay_time
        delay_samples = int(round(delay_ms * 0.001 * synth.sample_rate))
        delay_samples = int(np.clip(delay_samples, 1, len(audio) - 1))

        feedback = 0.70 * delay_feed
        wet = _echo_sum(audio, delay_samples, feedback, first_gain=1.0)

        out = audio + mix * wet

        peak = float(np.max(np.abs(out)) + 1e-12)
        if peak > 1.0:
            out = out / peak

        return out.astype(np.float32)


class SimpleReverb(SynthModule):
    PARAM_DEFAULTS = {
        "reverb_size": 0.45,
        "reverb_mix": 0.0,
    }

    PARAM_RANGES = {
        "reverb_size": (0.0, 1.0),
        "reverb_mix": (0.0, 1.0),
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("SimpleReverb requires an input signal.")

        audio = _as_float32(audio)

        mix = _clip01(patch.get("reverb_mix", self.PARAM_DEFAULTS["reverb_mix"]))
        if mix <= 1e-6:
            return audio

        size = _clip01(patch.get("reverb_size", self.PARAM_DEFAULTS["reverb_size"]))

        comb_times = np.array([0.0297, 0.0371, 0.0411, 0.0437], dtype=np.float32)
        scale = 0.75 + 0.65 * size
        feedback = 0.45 + 0.35 * size

        wet = np.zeros_like(audio, dtype=np.float32)

        for delay_sec in comb_times:
            delay_samples = int(round(float(delay_sec * scale) * synth.sample_rate))
            delay_samples = int(np.clip(delay_samples, 1, len(audio) - 1))
            # fix to eliminate "hiccup" when mix and size are large
            # wet += _echo_sum(audio, delay_samples, feedback, first_gain=1.0)
            wet += audio + _echo_sum(audio, delay_samples, feedback, first_gain=feedback)

        wet *= 0.20

        diffusion_times = np.array([0.0051, 0.0017], dtype=np.float32)
        diffusion_feedback = 0.55

        for delay_sec in diffusion_times:
            delay_samples = int(round(float(delay_sec * synth.sample_rate)))
            delay_samples = int(np.clip(delay_samples, 1, len(wet) - 1))
        
            wet = _allpass_diffuse(wet, delay_samples, diffusion_feedback)

        out = (1.0 - mix) * audio + mix * wet

        peak = float(np.max(np.abs(out)) + 1e-12)
        if peak > 1.0:
            out = out / peak

        return out.astype(np.float32)


class OutputStage(SynthModule):
    PARAM_DEFAULTS = {
        "master_gain": 0.65,
    }

    PARAM_RANGES = {
        "master_gain": (0.0, 1.0),
    }

    def __call__(self, audio, patch, synth):
        if audio is None:
            raise ValueError("OutputStage requires an input signal.")

        gain_param = _clip01(patch.get("master_gain", self.PARAM_DEFAULTS["master_gain"]))
        gain = 0.15 + 1.35 * gain_param

        out = gain * audio

        peak = float(np.max(np.abs(out)) + 1e-12)
        if peak > 1.5:
            out = 1.5 * out / peak

        return out.astype(np.float32)


class SimpleSynth:
    DEFAULT_GATING_RULES = [
        {"gate": "chorus_mix", "op": "<=", "value": 1e-6, "suppress": ["chorus_rate", "chorus_depth"]},
        {"gate": "delay_mix", "op": "<=", "value": 1e-6, "suppress": ["delay_time", "delay_feed"]},
        {"gate": "reverb_mix", "op": "<=", "value": 1e-6, "suppress": ["reverb_size"]},
    ]

    DEFAULT_EFFECT_ZERO_PROBS = {
        "chorus_mix": 0.70,
        "delay_mix": 0.70,
        "reverb_mix": 0.70,
    }

    def __init__(
        self,
        modules=None,
        sample_rate=44100,
        duration=2.0,
        note_duration=0.8,
        base_frequency=440.0,
    ):
        if modules is None:
            # by default, no output stage
            modules = [
                OscillatorBank(),
                BiquadLowPass(),
                SoftClip(),
                AmpEnvelope(),
                LightChorus(),
                FeedbackDelay(),
                SimpleReverb(),
            ]

        self.modules = list(modules)
        self.sample_rate = int(sample_rate)
        self.duration = float(duration)
        self.note_duration = float(note_duration)
        self.base_frequency = float(base_frequency)

        self.n_samples = int(round(self.sample_rate * self.duration))
        self.time = np.arange(self.n_samples, dtype=np.float32) / float(self.sample_rate)

        self.current_frequency = self.base_frequency
        self.current_note_duration = self.note_duration

        self._param_names = sorted(self.param_defaults().keys())

    def param_defaults(self):
        defaults = {}
        for module in self.modules:
            defaults.update(getattr(module, "PARAM_DEFAULTS", {}))
        return defaults

    def param_ranges(self):
        ranges = {}
        for module in self.modules:
            ranges.update(getattr(module, "PARAM_RANGES", {}))
        return ranges

    def param_names(self):
        return list(self._param_names)

    def default_patch(self):
        return dict(self.param_defaults())

    def patch_to_vec(self, patch):
        return np.array([patch[name] for name in self._param_names], dtype=np.float32)

    def vec_to_patch(self, vec):
        vec = np.asarray(vec, dtype=np.float32)
        if len(vec) != len(self._param_names):
            raise ValueError("Vector length does not match number of parameters.")

        return {
            name: float(vec[i])
            for i, name in enumerate(self._param_names)
        }

    def suppress_gated_params(self, patch, gating_rules=None):
        if gating_rules is None:
            gating_rules = self.DEFAULT_GATING_RULES

        out = dict(patch)
        ranges = self.param_ranges()

        for rule in gating_rules:
            gate = rule["gate"]
            op = _OPERATOR_MAP[rule["op"]]
            value = rule["value"]

            if gate in out and op(out[gate], value):
                for name in rule["suppress"]:
                    if name in out:
                        lo, _ = ranges.get(name, (0.0, 1.0))
                        out[name] = float(lo)

        return out
    
    def canonicalize_patch(
        self,
        patch,
        *,
        note_duration=None,
        gating_rules=None,
        pulse_shape_threshold=2.0 / 3.0,
    ):
        """Return a canonical representative of a patch.
    
        Parameters that are inactive under the current synth structure are set to
        fixed values, reducing arbitrary target variation for inverse models.
        """
    
        out = self.suppress_gated_params(
            patch,
            gating_rules=gating_rules,
        )
    
        defaults = self.param_defaults()
    
        current_note_duration = (
            self.note_duration
            if note_duration is None
            else float(note_duration)
        )
    
        if "osc_shape" in out and "osc_pulse_width" in out:
            if out["osc_shape"] <= pulse_shape_threshold:
                out["osc_pulse_width"] = float(defaults["osc_pulse_width"])
    
        if (
            "amp_env_attack" in out
            and "amp_env_decay" in out
            and "amp_env_sustain" in out
        ):
            attack = max(0.0, float(out["amp_env_attack"]))
    
            if attack >= current_note_duration:
                out["amp_env_decay"] = float(defaults["amp_env_decay"])
                out["amp_env_sustain"] = float(defaults["amp_env_sustain"])
    
        return out    

    def random_patch(
        self,
        seed=None,
        *,
        gamma=1.0,
        suppress_gated=False,
        sparse_effects=True,
        effect_zero_probs=None,
        gating_rules=None,
    ):
        if gamma <= 0:
            raise ValueError("gamma must be > 0.")

        rng = np.random.default_rng(seed)
        patch = self.default_patch()
        ranges = self.param_ranges()

        for name in self.param_names():
            if name in ranges:
                lo, hi = ranges[name]
                u = rng.random() ** gamma
                patch[name] = float(lo + (hi - lo) * u)

        if sparse_effects:
            probs = self.DEFAULT_EFFECT_ZERO_PROBS if effect_zero_probs is None else effect_zero_probs
            for name, prob_zero in probs.items():
                if name in patch and rng.random() < prob_zero:
                    lo, _ = ranges.get(name, (0.0, 1.0))
                    patch[name] = float(lo)

        if suppress_gated:
            patch = self.canonicalize_patch(patch, gating_rules=gating_rules)

        return patch

    def render(self, patch=None, frequency=None, note_duration=None):
        if patch is None:
            patch = self.default_patch()

        old_frequency = self.current_frequency
        old_note_duration = self.current_note_duration

        self.current_frequency = self.base_frequency if frequency is None else float(frequency)
        self.current_note_duration = self.note_duration if note_duration is None else float(note_duration)

        try:
            audio = None
            for module in self.modules:
                audio = module(audio, patch, self)
        finally:
            self.current_frequency = old_frequency
            self.current_note_duration = old_note_duration

        return _as_float32(audio)

    def play(self, patch=None, frequency=None, note_duration=None):
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")

        audio = self.render(patch=patch, frequency=frequency, note_duration=note_duration)
        sd.play(np.clip(audio, -1.0, 1.0), samplerate=self.sample_rate)
        sd.wait()
        return audio

    def generate_dataset(
        self,
        n_examples,
        seed=None,
        *,
        gamma=1.0,
        suppress_gated=True,
        sparse_effects=True,
        note_duration=None,
        note_duration_range=None,
        return_patches=False,
        return_note_durations=False,
    ):
        rng = np.random.default_rng(seed)

        X = []
        Y = []
        patches = []
        note_durations = []

        while len(X) < n_examples:
            patch_seed = None if seed is None else int(rng.integers(0, 2**31 - 1))

            patch = self.random_patch(
                seed=patch_seed,
                gamma=gamma,
                suppress_gated=suppress_gated,
                sparse_effects=sparse_effects,
            )

            current_note_duration = self.note_duration if note_duration is None else float(note_duration)

            if note_duration_range is not None:
                lo, hi = note_duration_range
                current_note_duration = float(rng.uniform(lo, hi))

            audio = self.render(patch, note_duration=current_note_duration)

            X.append([patch[name] for name in self.param_names()])
            Y.append(audio)
            patches.append(patch)
            note_durations.append(current_note_duration)

        X = np.asarray(X, dtype=np.float32)
        Y = np.stack(Y).astype(np.float32)
        note_durations = np.asarray(note_durations, dtype=np.float32)

        if return_patches and return_note_durations:
            return X, Y, patches, note_durations

        if return_patches:
            return X, Y, patches

        if return_note_durations:
            return X, Y, note_durations

        return X, Y


if __name__ == "__main__":
    synth = SimpleSynth(sample_rate=44100, duration=2.0, note_duration=0.7)

    patch = synth.random_patch(seed=0, suppress_gated=True)
    print("Param names:", synth.param_names())
    print("Patch:", patch)

    audio = synth.render(patch, frequency=220.0, note_duration=0.7)
    print("Rendered audio:", audio.shape, audio.dtype, float(np.max(np.abs(audio))))