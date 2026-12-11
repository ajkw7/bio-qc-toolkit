"""Validate and tune the auditor against real PhysioNet recordings.

Run this on a machine with internet access:

    python -m sqa validate --duration 600 --out validation/
    python -m sqa validate --tune --out validation/        # also writes tuned_ecg.json

Three checks:
  1. NSTDB ladder   MIT-BIH Noise Stress Test records 118/119 at SNR 24..-6 dB. Usable signal
                    should fall steadily as SNR falls (Spearman rho reported).
  2. Noise mixing   Recorded noise ('em' electrode motion, 'ma' muscle, 'bw' baseline wander)
                    mixed into clean MIT-BIH ECG at several SNRs, with exact ground truth.
  3. BIDMC PPG      Audit of real ICU PPG; no ground truth, so it shows the verdict
                    distribution and which records look suspicious (inspect them in the dashboard).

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
NOISE_RECORDS = {"em": "electrode motion", "ma": "muscle artefact", "bw": "baseline wander"}


# ---------------------------------------------------------------------------- loaders
class PhysioNetLoader:
    def __call__(self, pn_dir, record, channel=None, start_s=0.0, duration_s=None) -> Recording:
        return load_physionet(record, pn_dir, channel, start_s, duration_s)


class SyntheticLoader:
    """Offline stand-in that mimics the shape of each database (for --selftest only)."""

    def __call__(self, pn_dir, record, channel=None, start_s=0.0, duration_s=None) -> Recording:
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


def mixing_benchmark(load, duration_s, cfg, snrs=(12, 6, 0, -6), seeds=(0, 1), mitdb_records=("100",)):
    rows, cases = [], []
    from .tune import Case
    noises = {nz: load("nstdb", nz, None, 0.0, duration_s).x for nz in NOISE_RECORDS}
    for rec_name in mitdb_records:
        base = load("mitdb", rec_name, "MLII", 0.0, duration_s)
        for nz, label in NOISE_RECORDS.items():
            noise = noises[nz]
            for snr in snrs:
                for seed in seeds:
                    x, truth = mix_noise(base.x, noise, base.fs, n_events=5, snr_db=snr, seed=seed)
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


# ---------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sqa validate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=600, help="seconds loaded per record")
    ap.add_argument("--out", default="validation", help="output folder for CSVs / tuned config")
    ap.add_argument("--config", help="start from this thresholds JSON")
    ap.add_argument("--tune", action="store_true", help="tune ECG thresholds on the noise-mixing benchmark")
    ap.add_argument("--bidmc-records", type=int, default=53, help="how many BIDMC records to audit")
    ap.add_argument("--selftest", action="store_true", help="use synthetic stand-ins, no network")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config) if args.config else Config()
    load = SyntheticLoader() if args.selftest else PhysioNetLoader()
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

    cases = []
    try:
        mix, cases = mixing_benchmark(load, args.duration, cfg)
        mix.to_csv(out / "noise_mixing.csv", index=False)
        print("\n2. Noise mixing (recorded noise at known SNR, exact ground truth)")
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

    if args.tune and cases:
        from .tune import evaluate, tune
        train_cases = [c for c in cases if c.name.endswith("#s0")]
        test_cases = [c for c in cases if not c.name.endswith("#s0")]
        if not train_cases or not test_cases:
            train_cases, test_cases = cases, []
        before_tr = evaluate(cfg, train_cases)
        best, table = tune(train_cases, base=cfg, kind="ecg", val_cases=test_cases or None, verbose=True)
        after_tr = evaluate(best, train_cases)
        table.to_csv(out / "tuning_trials.csv", index=False)
        best.save(out / "tuned_ecg.json")
        print(f"\nTuning (train): F1.5 {before_tr['fbeta']:.3f} -> {after_tr['fbeta']:.3f} "
              f"(recall {after_tr['recall']:.2f}, precision {after_tr['precision']:.2f}); saved {out / 'tuned_ecg.json'}")
        if test_cases:
            before_te = evaluate(cfg, test_cases)
            after_te = evaluate(best, test_cases)
            print(f"Held-out test:  F1.5 {before_te['fbeta']:.3f} -> {after_te['fbeta']:.3f} "
                  f"(recall {after_te['recall']:.2f}, precision {after_te['precision']:.2f})")
    print("\nResults written to", out.resolve())
    return status


if __name__ == "__main__":
    raise SystemExit(main())
