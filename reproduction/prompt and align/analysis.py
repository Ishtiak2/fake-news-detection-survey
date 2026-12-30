"""Derives the extra tables in NOTES.md from the raw logs.
Usage: python analysis.py <path to authors' repo>/logs/logs_archive   (run from this folder)"""
import re, sys
from pathlib import Path
import numpy as np

ref_dir, ours_dir = Path(sys.argv[1]), Path(__file__).parent / "results_pack"

def accs(path):
    return np.array([float(x) for x in re.findall(r"All acc\.s:\[(.*?)\]", path.read_text())[-1].split(",")])

for n, epochs in [(16, 3), (32, 3), (64, 5), (128, 5)]:
    name = f"log_politifact_fewshot_{n}_samples_Prompt-and-Align_t5.iter20"
    ours, ref = accs(ours_dir / name), accs(ref_dir / name)
    out = (ours_dir / f"run_politifact_{n}shot_20runs.txt").read_text(errors="replace").replace("\r", "\n")
    last = lambda label: np.array([float(v) for e, v in re.findall(rf"Epoch (\d+) \| {label} ([\d.]+)", out) if int(e) == epochs - 1])
    lm, train = last(r"Prompting Test Acc\."), last(r"Train Acc\.")
    gap = (ours.mean() - ref.mean()) * 100
    se = np.sqrt(ours.var(ddof=1) / len(ours) + ref.var(ddof=1) / len(ref)) * 100
    print(f"n={n}: gap {gap:.2f}, SE of difference {se:.2f}, gap/SE {gap/se:.1f} | "
          f"median ours {np.median(ours)*100:.1f} authors {np.median(ref)*100:.1f} | range ours {ours.min()*100:.1f}-{ours.max()*100:.1f} | "
          f"prompting only {lm.mean()*100:.1f}, after graph {ours.mean()*100:.1f}, runs improved {(ours > lm + 1e-4).sum()}/{len(lm)} | "
          f"final train acc {train.mean()*100:.1f}")
