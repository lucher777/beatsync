"""Download MIMIC PERform AF & Non-AF 20-min ECG+PPG segments directly from PhysioNet
(mimic3wdb-matched/1.0) using Peter H. Charlton's official collate_mimic_perform_af_dataset.m list.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data")))
OUT_DIR = DATA_ROOT / "mimic_perform_af"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Official MIMIC PERform AF list from peterhcharlton/ppg-beats collate_mimic_perform_af_dataset.m
STAYS = [
    (0, 608, "p000608-2167-03-09-11-54", ""),
    (0, 776, "p000776-2184-04-30-15-16", ""),
    (1, 946, "p000946-2120-05-14-08-08", "00:00:00"),
    (1, 4490, "p004490-2151-01-07-12-36", "00:00:00"),
    (0, 4829, "p004829-2103-08-30-21-52", ""),
    (1, 75796, "p075796-2198-07-25-23-40", "00:00:00"),
    (1, 9526, "p009526-2113-11-17-02-12", "00:00:28"),
    (0, 10391, "p010391-2183-12-25-10-15", ""),
    (0, 13072, "p013072-2194-01-22-16-13", ""),
    (0, 13136, "p013136-2133-11-09-16-58", ""),
    (1, 14079, "p014079-2182-09-24-13-41", "00:00:00"),
    (0, 15852, "p015852-2148-05-03-18-39", ""),
    (0, 16684, "p016684-2188-01-29-00-06", ""),
    (0, 17344, "p017344-2169-07-17-17-32", ""),
    (0, 19608, "p019608-2125-02-05-04-57", ""),
    (1, 22954, "p022954-2136-02-29-17-52", "00:00:00"),
    (0, 23824, "p023824-2182-11-27-14-22", ""),
    (1, 25117, "p025117-2202-03-15-20-28", "00:01:30"),
    (1, 26377, "p026377-2111-11-17-16-46", "00:03:41"),
    (0, 26964, "p026964-2147-01-11-18-03", ""),
    (0, 29512, "p029512-2188-02-27-18-10", ""),
    (1, 43613, "p043613-2185-01-18-23-52", "00:00:49"),
    (1, 50089, "p050089-2157-08-23-16-37", "00:06:29"),
    (0, 50384, "p050384-2195-01-30-02-21", ""),
    (0, 55204, "p055204-2132-06-30-09-34", ""),
    (0, 58932, "p058932-2120-10-13-23-15", ""),
    (0, 62160, "p062160-2153-10-03-14-49", ""),
    (1, 63039, "p063039-2157-03-29-13-35", "00:00:00"),
    (0, 63628, "p063628-2176-07-02-20-38", ""),
    (1, 68956, "p068956-2107-04-21-16-05", "00:00:03"),
    (1, 69339, "p069339-2133-12-09-21-14", "00:02:47"),
    (1, 75371, "p075371-2119-08-22-00-53", "00:28:07"),
    (1, 77729, "p077729-2120-08-31-01-03", "00:00:27"),
    (1, 87275, "p087275-2108-08-29-12-53", "00:00:17"),
    (1, 79998, "p079998-2101-10-21-21-31", "00:01:11"),
    (1, 81349, "p081349-2120-02-11-06-35", "00:00:00"),
    (1, 85866, "p085866-2178-03-20-17-11", "00:01:30"),
    (0, 87675, "p087675-2104-12-05-03-53", ""),
    (1, 89565, "p089565-2174-05-12-00-07", "00:00:51"),
    (0, 89964, "p089964-2154-05-21-14-53", ""),
    (0, 92289, "p092289-2183-03-17-23-12", ""),
    (1, 92846, "p092846-2129-12-21-13-12", "00:00:00"),
    (1, 94847, "p094847-2112-02-12-19-56", "00:01:14"),
    (0, 97547, "p097547-2125-10-21-23-43", ""),
    (1, 99674, "p099674-2105-06-13-00-07", "00:00:07"),
]


def hms_to_sec(s: str) -> int:
    if not s:
        return 0
    h, m, sec = [int(x) for x in s.split(":")]
    return h * 3600 + m * 60 + sec


def main() -> None:
    t0 = time.time()
    meta_rows = []
    af_ok, non_af_ok = 0, 0
    req_sec = 1200  # 20 min per subject
    for is_af, sid, rec_name, onset in STAYS:
        # Collect up to 20 AF and 20 non-AF subjects with valid ECG+PLETH
        if is_af == 1 and af_ok >= 20:
            continue
        if is_af == 0 and non_af_ok >= 20:
            continue
        tag = "af" if is_af else "non_af"
        out_npz = OUT_DIR / f"mimic_{tag}_p{sid:06d}.npz"
        if out_npz.exists():
            d = np.load(out_npz)
            meta_rows.append({"subject_id": f"p{sid:06d}", "af": is_af, "record": rec_name, "fs": float(d["fs"]), "n_samples": int(len(d["ecg"])), "file": out_npz.name})
            if is_af:
                af_ok += 1
            else:
                non_af_ok += 1
            continue

        p_dir = f"mimic3wdb-matched/1.0/p{sid:06d}"[:len("mimic3wdb-matched/1.0/p00")] + f"/p{sid:06d}"
        # MIMIC-III matched folder structure: mimic3wdb-matched/1.0/p00/p000608/
        pn_dir = f"mimic3wdb-matched/1.0/p{sid:06d}"
        prefix = f"p{sid:06d}"[:3]
        pn_dir = f"mimic3wdb-matched/1.0/{prefix}/p{sid:06d}"
        try:
            hdr = wfdb.rdheader(rec_name, pn_dir=pn_dir, rd_segments=True)
            fs = float(hdr.fs)
            if abs(fs - 125.0) > 1.0:
                continue
            onset_samp = int(hms_to_sec(onset) * fs)
            # Find a contiguous segment of >= 20 min after onset that contains PLETH and an ECG lead
            seg_offset = 0
            picked = None
            for seg_name, seg_len, seg_hdr in zip(hdr.seg_name, hdr.seg_len, hdr.segments):
                seg_end = seg_offset + seg_len
                if seg_name != "~" and seg_hdr is not None and seg_end >= onset_samp + int(req_sec * fs):
                    sigs = seg_hdr.sig_name or []
                    pleth_idx = next((i for i, n in enumerate(sigs) if "PLETH" in n.upper()), None)
                    ecg_idx = next((i for i, n in enumerate(sigs) if n.upper() in ("II", "III", "V", "AVR", "I", "MCL1")), None)
                    if pleth_idx is not None and ecg_idx is not None:
                        local_start = max(0, onset_samp - seg_offset)
                        if seg_len - local_start >= int(req_sec * fs):
                            picked = (seg_name, local_start, ecg_idx, pleth_idx, sigs[ecg_idx], sigs[pleth_idx])
                            break
                seg_offset = seg_end

            if picked is None:
                print(f"SKIP p{sid:06d} ({tag}): no 20-min ECG+PLETH segment found", flush=True)
                continue

            seg_name, local_start, ecg_idx, pleth_idx, ecg_name, pleth_name = picked
            rec = wfdb.rdrecord(
                seg_name,
                pn_dir=pn_dir,
                sampfrom=local_start,
                sampto=local_start + int(req_sec * fs),
                channels=[ecg_idx, pleth_idx],
            )
            sig = rec.p_signal
            ecg = sig[:, 0].astype(np.float64)
            ppg = sig[:, 1].astype(np.float64)
            # Reject segments with > 2% NaNs or flatline
            nan_frac = max(float(np.mean(~np.isfinite(ecg))), float(np.mean(~np.isfinite(ppg))))
            if nan_frac > 0.02 or np.nanstd(ecg) < 1e-4 or np.nanstd(ppg) < 1e-4:
                print(f"SKIP p{sid:06d} ({tag}): poor quality (nan={nan_frac:.3f})", flush=True)
                continue
            # Linearly fill tiny isolated NaNs if any
            for arr in (ecg, ppg):
                bad = ~np.isfinite(arr)
                if np.any(bad):
                    idx = np.arange(arr.size)
                    arr[bad] = np.interp(idx[bad], idx[~bad], arr[~bad])

            np.savez_compressed(out_npz, ecg=ecg, ppg=ppg, fs=fs, ecg_lead=ecg_name, ppg_lead=pleth_name, af=is_af)
            meta_rows.append({
                "subject_id": f"p{sid:06d}", "af": is_af, "record": rec_name, "segment": seg_name,
                "ecg_lead": ecg_name, "ppg_lead": pleth_name, "fs": fs, "n_samples": int(ecg.size), "file": out_npz.name
            })
            if is_af:
                af_ok += 1
            else:
                non_af_ok += 1
            print(f"OK p{sid:06d} ({tag}) [{ecg_name}/{pleth_name}] {ecg.size/fs:.0f}s (AF={af_ok}, NonAF={non_af_ok})", flush=True)
        except Exception as exc:
            print(f"ERR p{sid:06d} ({tag}): {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(meta_rows).to_csv(OUT_DIR / "manifest.csv", index=False)
    print(f"DONE: AF={af_ok}, Non-AF={non_af_ok} in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
