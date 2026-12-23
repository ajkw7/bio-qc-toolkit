"""Validate and tune the auditor against real PhysioNet recordings.

Needs internet access, or ``--data-dir`` with one folder per database (nstdb, mitdb, bidmc, wrist):

    python -m sqa validate --duration 600 --out validation/
    python -m sqa validate --tune --out validation/        # also writes tuned_ecg.json

Four checks:
  1. NSTDB ladder   MIT-BIH Noise Stress Test records 118/119 at SNR 24..-6 dB. Usable signal
                    should fall steadily as SNR falls (Spearman rho reported).
  2. Noise mixing   Recorded noise ('em' electrode motion, 'ma' muscle, 'bw' baseline wander)
                    mixed into clean MIT-BIH ECG at several SNRs, with exact ground truth.
  3. BIDMC PPG      Audit of real ICU PPG; no ground truth, so it shows the verdict
                    distribution and which records look suspicious (inspect them in the dashboard).
  4. Wrist PPG      PPG recorded with an accelerometer while walking, running and cycling: does the
                    accelerometer mask agree with the motion found in the PPG alone, and does
                    usable signal fall as measured movement rises?

``--tune`` picks thresholds on TRAIN_RECORDS and scores them on TEST_RECORDS. The two share no
patient and use different halves of each noise recording. ``deploy_decision`` then says whether the tuned file
is worth using; 118 and 119 are in neither set because the NSTDB records are made from them.

``--selftest`` runs the identical code on synthetic stand-ins (no network) to prove the
pipeline works; its numbers say nothing about real data.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from .audit import audit_long
from .benchmark import mix_noise, score
from .detectors import Config
from .io import Recording, load_physionet
from .synth import clean_signal, inject_artefacts

LADDER = [("24", 24), ("18", 18), ("12", 12), ("06", 6), ("00", 0), ("_6", -6)]
TRAIN_RECORDS = ("100", "103", "106", "112", "114", "116", "122", "205", "209", "219", "223", "230")
TEST_RECORDS = ("101", "105", "111", "113", "115", "121", "123", "200", "208", "213", "220", "234")
WRIST_RECORDS = ("s1_walk", "s2_walk", "s3_walk", "s6_walk", "s8_walk", "s9_walk", "s3_run", "s4_run", "s5_run",
                 "s6_run", "s8_run", "s1_high_resistance_bike", "s2_high_resistance_bike", "s3_high_resistance_bike",
                 "s1_low_resistance_bike", "s2_low_resistance_bike", "s3_low_resistance_bike", "s5_low_resistance_bike",
                 "s6_low_resistance_bike")
NOISE_RECORDS = {"em": "electrode motion", "ma": "muscle artefact", "bw": "baseline wander"}


# ---------------------------------------------------------------------------- loaders
class PhysioNetLoader:
    """Downloads from physionet.org, or reads ``data_dir/<database>/<record>`` when ``data_dir`` is given."""

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir) if data_dir else None

    def __call__(self, pn_dir, record, channel=None, start_s=0.0, duration_s=None, accel_channels=None) -> Recording:
        local = str(self.data_dir / pn_dir) if self.data_dir else None
        return load_physionet(record, pn_dir, channel, start_s, duration_s, accel_channels, local_dir=local)


class SyntheticLoader:
    """Offline stand-in that mimics the shape of each database (for --selftest only)."""

    def __call__(self, pn_dir, record, channel=None, start_s=0.0, duration_s=None, accel_channels=None) -> Recording:
        dur = duration_s or 300
        seed = zlib.crc32(f"{pn_dir}/{record}".encode()) % 10_000
        if pn_dir == "nstdb" and record in NOISE_RECORDS:
            fs = 360.0
            rng = np.random.default_rng(seed)
            band = {"em": (0.5, 8.0), "ma": (5.0, 60.0), "bw": (0.05, 0.5)}[record]
            sos = signal.butter(3, [band[0] / (fs / 2), band[1] / (fs / 2)], "band", output="sos")
            return Recording(signal.sosfiltfilt(sos, rng.standard_normal(int(dur * fs))), fs, f"{pn_dir}/{record}", "noise")
        if pn_dir == "nstdb":
            snr = dict(LADDER)[record[-2:]] if record[-2:] in dict(LADDER) else 0
            fs = 360.0
            _, x = clean_signal("ecg", dur, fs, seed=seed, arrhythmia=True)
            n_bursts = int(np.clip((24 - snr) / 6, 0, 6) * 1.5)
            xa, _ = inject_artefacts(x, fs, "ecg", 0, 0, n_bursts, False, seed)
            return Recording(xa, fs, f"{pn_dir}/{record}", "MLII")
        if pn_dir == "wrist":
            fs = 256.0
            rng = np.random.default_rng(seed)
            _, x = clean_signal("ppg", dur, fs, seed=seed)
            xa, truth = inject_artefacts(x, fs, "ppg", 0, 0, 1 + seed % 5, False, seed)
            accel = rng.normal(0, 0.05, (len(x), 3)) + truth["motion"][:, None] * rng.normal(0, 3.0, (len(x), 3))
            return Recording(xa, fs, f"{pn_dir}/{record}", "wrist_ppg", accel=accel, accel_fs=fs)
        if pn_dir == "bidmc":
            fs = 125.0
            _, x = clean_signal("ppg", min(dur, 480), fs, seed=seed)
            xa, _ = inject_artefacts(x, fs, "ppg", seed % 3, seed % 2, seed % 4, bool(seed % 2), seed)
            return Recording(xa, fs, f"{pn_dir}/{record}", "PLETH,")
        fs = 360.0
        _, x = clean_signal("ecg", dur, fs, seed=seed, arrhythmia=True)
        return Recording(x, fs, f"{pn_dir}/{record}", "MLII")


# ---------------------------------------------------------------------------- checks
def nstdb_ladder(load, duration_s, cfg):
    rows = []
    for base in ("118", "119"):
        for suffix, snr in LADDER:
            name = f"{base}e{suffix}"
            try:
                rec = load("nstdb", name, None, 0.0, duration_s)
                s = audit_long(rec.x, rec.fs, "ecg", cfg).summary
                rows.append(dict(record=name, snr_db=snr, usable=s["usable_fraction"], verdict=s["verdict"],
                                 motion=s["artefact_fraction"]["motion"], dropout=s["artefact_fraction"]["dropout"]))
            except Exception as exc:
                rows.append(dict(record=name, snr_db=snr, usable=np.nan, verdict=f"ERROR {exc}"[:60]))
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["usable"])
    rho = float(stats.spearmanr(ok["snr_db"], ok["usable"])[0]) if len(ok) > 3 else float("nan")
    return df, rho


def mixing_benchmark(load, duration_s, cfg, snrs=(12, 6, 0, -6), seeds=(0,), mitdb_records=TEST_RECORDS,
                     noise_start_s=0.0):
    rows, cases = [], []
    from .tune import Case
    noises = {nz: load("nstdb", nz, None, noise_start_s, duration_s).x for nz in NOISE_RECORDS}
    for rec_name in mitdb_records:
        base = load("mitdb", rec_name, "MLII", 0.0, duration_s)
        for nz, label in NOISE_RECORDS.items():
            noise = noises[nz]
            for snr in snrs:
                for seed in seeds:
                    place = zlib.crc32(f"{rec_name}{nz}{snr}{seed}".encode())  # different spans in every case
                    x, truth = mix_noise(base.x, noise, base.fs, n_events=5, snr_db=snr, seed=place)
                    res = audit_long(x, base.fs, "ecg", cfg)
                    sc = score(~res.usable_mask, truth, base.fs)
                    rows.append(dict(record=rec_name, noise=nz, kind=label, snr_db=snr, seed=seed, **sc))
                    cases.append(Case(x, base.fs, "ecg", truth, f"{rec_name}:{nz}@{snr}dB#s{seed}"))
    return pd.DataFrame(rows), cases


def bidmc_audit(load, records, duration_s, cfg):
    rows = []
    for r in records:
        try:
            rec = load("bidmc", r, "PLETH", 0.0, duration_s)
            s = audit_long(rec.x, rec.fs, "ppg", cfg).summary
            rows.append(dict(record=r, verdict=s["verdict"], usable=s["usable_fraction"],
                             **{k: v for k, v in s["artefact_fraction"].items()}, slow_drift=s["drift_trend"].get("flagged", False)))
        except Exception as exc:
            rows.append(dict(record=r, verdict=f"ERROR {exc}"[:60]))
    return pd.DataFrame(rows)


def wrist_audit(load, records, duration_s, cfg):
    """PPG with an accelerometer on the same wrist. Returns (table, Spearman rho of movement vs usable PPG).

    ``usable`` comes from the PPG alone (``accel_mode="annotate"``), so rho compares two independent
    measurements; ``usable_with_accel`` is what the default ``flag`` mode reports.
    """
    rows = []
    for r in records:
        try:
            rec = load("wrist", r, "wrist_ppg", 0.0, duration_s, accel_channels=["low_noise_accelerometer"])
            res = audit_long(rec.x, rec.fs, "ppg", cfg.replace(accel_mode="annotate"), accel=rec.accel, accel_fs=rec.accel_fs)
            flag = audit_long(rec.x, rec.fs, "ppg", cfg.replace(accel_mode="flag"), accel=rec.accel, accel_fs=rec.accel_fs)
            info = res.summary.get("accelerometer", {})
            rows.append(dict(record=r, movement=float(np.nanmedian(np.nanstd(_blocks(rec.accel, rec.accel_fs), axis=1))),
                             usable=res.summary["usable_fraction"], usable_with_accel=flag.summary["usable_fraction"],
                             accel_active=info.get("active_fraction", np.nan),
                             signal_motion_given_accel=info.get("signal_motion_given_accel", np.nan)))
        except Exception as exc:
            rows.append(dict(record=r, movement=np.nan, usable=np.nan, error=f"{exc}"[:60]))
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["usable", "movement"])
    return df, float(stats.spearmanr(ok["movement"], ok["usable"])[0]) if len(ok) > 3 else float("nan")


def _blocks(accel, fs, seconds=1.0):
    """Accelerometer magnitude cut into one-second blocks (rows)."""
    mag = np.linalg.norm(np.asarray(accel, float).reshape(len(accel), -1), axis=1)
    w = max(1, int(fs * seconds))
    return mag[: len(mag) // w * w].reshape(-1, w)


def deploy_decision(base: Config, tuned: Config, cases, load, duration_s, mapper=map, beta=1.5, n_boot=2000) -> dict:
    """Is the tuned config usefully better on held-out records, beyond chance and without eating clean signal?

    Resamples whole records (cases from one record are not independent) for a 95% interval of the F-beta gain, and
    compares usable signal on the same records with no noise added. A gain under 0.02 can be statistically clear
    and still not be worth moving everyone's thresholds for, so it does not count.
    """
    from .tune import score_case
    names = np.array([c.name.split(":")[0] for c in cases])
    sc = {k: np.array(list(mapper(score_case, [(cfg, c, 1.5) for c in cases]))) for k, cfg in (("base", base), ("tuned", tuned))}

    def gain(idx):
        def f(a):
            r, p = a[idx].mean(axis=0)
            return (1 + beta ** 2) * p * r / max(beta ** 2 * p + r, 1e-12)
        return f(sc["tuned"]) - f(sc["base"])

    rng = np.random.default_rng(0)
    recs = [np.flatnonzero(names == r) for r in sorted(set(names))]
    boot = [gain(np.concatenate([recs[i] for i in rng.integers(0, len(recs), len(recs))])) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    loss = []
    for r in sorted(set(names)):
        x = load("mitdb", r, "MLII", 0.0, duration_s)
        u = [audit_long(x.x, x.fs, "ecg", c).summary["usable_fraction"] for c in (base, tuned)]
        loss.append(u[0] - u[1])
    out = dict(gain=float(gain(np.arange(len(cases)))), gain_lo=float(lo), gain_hi=float(hi),
               clean_usable_loss=float(np.mean(loss)), worst_clean_loss=float(np.max(loss)))
    out["deploy"] = bool(lo > 0 and out["gain"] >= 0.02 and out["clean_usable_loss"] <= 0.01 and out["worst_clean_loss"] <= 0.05)
    return out


# ---------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sqa validate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=600, help="seconds loaded per record")
    ap.add_argument("--out", default="validation", help="output folder for CSVs / tuned config")
    ap.add_argument("--config", help="start from this thresholds JSON")
    ap.add_argument("--tune", action="store_true", help="tune ECG thresholds on the noise-mixing benchmark")
    ap.add_argument("--bidmc-records", type=int, default=53, help="how many BIDMC records to audit")
    ap.add_argument("--data-dir", help="read records from <data-dir>/<database>/ instead of downloading")
    ap.add_argument("--jobs", type=int, default=4, help="processes used for tuning")
    ap.add_argument("--selftest", action="store_true", help="use synthetic stand-ins, no network")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config) if args.config else Config()
    load = SyntheticLoader() if args.selftest else PhysioNetLoader(args.data_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "SELFTEST (synthetic stand-ins, not real data)" if args.selftest else "PhysioNet"
    print(f"== sqa validation: {tag} ==")
    status = 0

    try:
        lad, rho = nstdb_ladder(load, args.duration, cfg)
        lad.to_csv(out / "nstdb_ladder.csv", index=False)
        print("\n1. NSTDB ladder (usable fraction should rise with SNR)")
        print(lad.round(3).to_string(index=False))
        ok = rho >= 0.8
        print(f"Spearman rho(SNR, usable) = {rho:.2f}  ->  {'OK' if ok else 'CHECK: detector does not track noise level'}")
        status |= 0 if ok else 1
    except Exception as exc:
        print(f"1. NSTDB ladder failed: {exc}")
        status |= 1

    # the noise recordings are 30 min long: tuning uses the first half, testing the second
    mix_s = min(args.duration, 300.0)
    test_cases = []
    try:
        mix, test_cases = mixing_benchmark(load, mix_s, cfg, noise_start_s=900.0)
        mix.to_csv(out / "noise_mixing.csv", index=False)
        print(f"\n2. Noise mixing (recorded noise at known SNR, exact ground truth, {mix['record'].nunique()} records)")
        print(mix.groupby(["noise", "snr_db"])[["recall", "precision", "event_recall"]].mean().round(2).to_string())
    except Exception as exc:
        print(f"2. Noise-mixing benchmark failed: {exc}")
        status |= 1

    try:
        n = min(args.bidmc_records, 53)
        bd = bidmc_audit(load, [f"bidmc{i:02d}" for i in range(1, n + 1)], args.duration, cfg)
        bd.to_csv(out / "bidmc_audit.csv", index=False)
        print(f"\n3. BIDMC PPG: {len(bd)} records")
        print(bd["verdict"].value_counts().to_string())
        worst = bd.sort_values("usable").head(5)
        print("least usable records (inspect these in the dashboard):")
        print(worst.round(3).to_string(index=False))
    except Exception as exc:
        print(f"3. BIDMC audit failed: {exc}")
        status |= 1

    try:
        wr, rho = wrist_audit(load, WRIST_RECORDS, args.duration, cfg)
        wr.to_csv(out / "wrist_accel.csv", index=False)
        print("\n4. Wrist PPG with accelerometer")
        print(wr.round(3).to_string(index=False))
        print(f"Spearman rho(movement, usable PPG) = {rho:.2f}  (should be negative)")
    except Exception as exc:
        print(f"4. Wrist audit failed: {exc}")
        status |= 1

    if args.tune and test_cases:
        from concurrent.futures import ProcessPoolExecutor

        from .tune import tune
        # only noise as strong as the ECG or stronger: at 6-12 dB the beats are still readable, and rewarding
        # their removal would tune the auditor to throw away good signal
        hard = [c for c in test_cases if int(c.name.split("@")[1].split("dB")[0]) <= 0]
        _, train_cases = mixing_benchmark(load, mix_s, cfg, snrs=(0, -6), mitdb_records=TRAIN_RECORDS)
        with ProcessPoolExecutor(args.jobs) as ex:
            def mapper(fn, jobs):
                return ex.map(fn, jobs, chunksize=4)
            best, table = tune(train_cases, base=cfg, kind="ecg", val_cases=hard, verbose=True, mapper=mapper)
            table.to_csv(out / "tuning_trials.csv", index=False)
            best.save(out / "tuned_ecg.json")
            d = deploy_decision(cfg, best, hard, load, mix_s, mapper)
        first, last = table.iloc[0], table[table["chosen"]].iloc[-1]
        print(f"\nTuning (train records): F1.5 {first['fbeta']:.3f} -> {last['fbeta']:.3f}; saved {out / 'tuned_ecg.json'}")
        print(f"Held-out records:       F1.5 {first['val_fbeta']:.3f} -> {last['val_fbeta']:.3f}, "
              f"gain {d['gain']:+.3f} (95% interval {d['gain_lo']:+.3f} to {d['gain_hi']:+.3f})")
        print(f"Clean held-out signal discarded by the tuned config: {d['clean_usable_loss']:+.1%} on average, "
              f"{d['worst_clean_loss']:+.1%} in the worst record")
        print("Recommendation:", "deploy tuned_ecg.json" if d["deploy"] else "keep the default thresholds")
    print("\nResults written to", out.resolve())
    return status


if __name__ == "__main__":
    raise SystemExit(main())
