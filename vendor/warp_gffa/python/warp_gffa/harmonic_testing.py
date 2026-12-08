from fractions import Fraction
import math


def hdiag(F, H, tobs: float, fmin: float, fmax: float, denom_max: int = 100):
    if not (fmax > fmin > 0.0):
        # Default reasonable radio frequencies (e.g. 1100 to 1500 MHz) if not specified
        fmin = 1.1e9
        fmax = 1.5e9
    if not tobs > 0.0:
        raise ValueError("tobs must be > 0")

    def pulse_width(X):
        ducy = getattr(X, "ducy", getattr(X, "duty_cycle", 0.05))
        freq = getattr(X, "freq", getattr(X, "frequency", 1.0))
        return max(ducy / freq, 1e-6)

    freq_F = getattr(F, "freq", getattr(F, "frequency", 1.0))
    freq_H = getattr(H, "freq", getattr(H, "frequency", 1.0))
    ducy_F = getattr(F, "ducy", getattr(F, "duty_cycle", 0.05))
    ducy_H = getattr(H, "ducy", getattr(H, "duty_cycle", 0.05))
    dm_F = getattr(F, "dm", 0.0)
    dm_H = getattr(H, "dm", 0.0)
    snr_F = getattr(F, "snr", 0.0)
    snr_H = getattr(H, "snr", 0.0)

    if freq_F <= freq_H:
        slow_freq, fast_freq = freq_F, freq_H
        fast_ducy = ducy_H
    else:
        slow_freq, fast_freq = freq_H, freq_F
        fast_ducy = ducy_F

    if slow_freq <= 0.0:
        ratio = 1.0
    else:
        ratio = fast_freq / slow_freq

    fraction = Fraction(ratio).limit_denominator(denom_max)

    phase_absdiff_turns = abs(float(fraction) * slow_freq - fast_freq) * tobs
    phase_distance = phase_absdiff_turns / max(fast_ducy, 1e-5)

    if freq_H < freq_F and fraction != 0:
        fraction = 1 / fraction

    kdm = 4.15e3
    dm_absdiff = abs(dm_F - dm_H)
    dm_delay_absdiff = dm_absdiff * kdm * abs((fmin * 1e-6)**-2 - (fmax * 1e-6)**-2)
    dm_distance = dm_delay_absdiff / min(pulse_width(F), pulse_width(H))

    expected_factor = math.sqrt(fraction.numerator * fraction.denominator) if (fraction.numerator * fraction.denominator) > 0 else 1.0
    harmonic_snr_expected = snr_F / expected_factor
    snr_distance = abs(snr_H - harmonic_snr_expected)

    return {
        "fraction": fraction,
        "phase_absdiff_turns": phase_absdiff_turns,
        "phase_distance": phase_distance,
        "dm_absdiff": dm_absdiff,
        "dm_delay_absdiff": dm_delay_absdiff,
        "dm_distance": dm_distance,
        "harmonic_snr_expected": harmonic_snr_expected,
        "snr_distance": snr_distance,
    }


def htest(
    F,
    H,
    tobs: float,
    fmin: float = 1.1e9,
    fmax: float = 1.5e9,
    denom_max: int = 100,
    phase_distance_max: float = 1.0,
    dm_distance_max: float = 3.0,
    snr_distance_max: float = 5.0,
):
    dvals = hdiag(F, H, tobs, fmin, fmax, denom_max=denom_max)
    related = (
        dvals["phase_distance"] <= phase_distance_max
        and dvals["dm_distance"] <= dm_distance_max
        and dvals["snr_distance"] <= snr_distance_max
    )
    return related, dvals["fraction"]
