import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

if os.name == "nt":
    conda_dll_dir = str(Path(sys.prefix) / "Library" / "bin")
    os.environ["PATH"] = conda_dll_dir + os.pathsep + os.environ.get("PATH", "")
    os.add_dll_directory(conda_dll_dir)

import soundfile as sf
import torch
from safetensors.torch import load_file
from tqdm import tqdm

from model import SpectraAASIST3


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Spectra-AASIST3 on ASVspoof5 Track 1 eval.")
    parser.add_argument("--asvspoof5-root", default=r"D:\BK\Speech\ASVspoof5")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--wav2vec-path", default=r"D:\BK\Speech\pretrained_models_wav2vec")
    parser.add_argument("--checkpoint", default=r"D:\BK\Speech\Spectra-AASIST3\model.safetensors")
    parser.add_argument("--output-dir", default=r"D:\BK\Speech\Spectra-AASIST3\.eval_results\asvspoof5_eval")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-samples", type=int, default=64600)
    parser.add_argument("--preemph", type=float, default=0.97)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N trials, useful for smoke tests.")
    parser.add_argument("--random", action="store_true", help="Shuffle trials randomly before applying --limit.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --random shuffle.")
    parser.add_argument("--skip-missing", action="store_true", help="Skip protocol entries whose FLAC file is absent.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def read_protocol(path):
    trials = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            utt_id = parts[1]
            label = parts[8]
            trials.append((utt_id, label))
    return trials


def build_file_index(root):
    root = Path(root)
    index = {}
    for audio_file in root.glob("flac_E_*/flac_E_eval/*.flac"):
        index[audio_file.stem] = str(audio_file)
    return index


def pad_or_crop_first(x, max_samples):
    if x.shape[0] >= max_samples:
        return x[:max_samples]
    repeats = int(max_samples / max(1, x.shape[0])) + 1
    return np.tile(x, repeats)[:max_samples]


def preemphasis(x, coeff):
    if coeff <= 0:
        return x
    if x.size == 0:
        return x
    return np.append(x[0], x[1:] - coeff * x[:-1]).astype(np.float32)


def load_audio(path, max_samples, preemph):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != 16000:
        raise ValueError(f"{path} has sample rate {sr}, expected 16000")
    x = preemphasis(x.astype(np.float32, copy=False), preemph)
    return pad_or_crop_first(x, max_samples).astype(np.float32, copy=False)


def remap_weight_norm_keys(state):
    remapped = OrderedDict()
    for key, value in state.items():
        key = key.replace(
            ".parametrizations.weight.original0",
            ".weight_g",
        ).replace(
            ".parametrizations.weight.original1",
            ".weight_v",
        )
        remapped[key] = value
    return remapped


def load_model(args):
    ssl_model_name_or_path = args.wav2vec_path
    config_path = Path(args.wav2vec_path) / "config.json"
    if config_path.exists():
        model_type = json.loads(config_path.read_text(encoding="utf-8")).get("model_type")
        if model_type == "wavlm":
            print(
                "WARNING: local SSL config is WavLM, but Spectra-AASIST3 checkpoint "
                "matches Wav2Vec2/XLS-R. Using offline XLS-R architecture and loading "
                "SSL weights from the safetensors checkpoint."
            )
            ssl_model_name_or_path = "__xlsr_300m_config__"
    model = SpectraAASIST3(ssl_model_name_or_path=ssl_model_name_or_path)
    state = remap_weight_norm_keys(load_file(args.checkpoint, device="cpu"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    serious_missing = [k for k in missing if "masked_spec_embed" not in k]
    if serious_missing or unexpected:
        print("WARNING: checkpoint did not load perfectly.")
        print(f"  missing: {len(missing)} total, {serious_missing[:10]}")
        print(f"  unexpected: {len(unexpected)} total, {unexpected[:10]}")
    model.to(args.device)
    model.eval()
    return model


def compute_det_curve(target_scores, nontarget_scores):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))
    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]
    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)
    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))
    return frr, far, thresholds


def compute_eer(target_scores, nontarget_scores):
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    idx = np.argmin(np.abs(frr - far))
    return float(np.mean((frr[idx], far[idx]))), frr, far, thresholds


def compute_mindcf(frr, far, thresholds, p_spoof=0.05, c_miss=1, c_fa=10):
    p_target = 1 - p_spoof
    costs = c_miss * frr * p_target + c_fa * far * (1 - p_target)
    idx = int(np.argmin(costs))
    c_def = min(c_miss * p_target, c_fa * (1 - p_target))
    return float(costs[idx] / c_def), float(thresholds[idx])


def compute_cllr(target_scores, nontarget_scores):
    target_scores = np.asarray(target_scores)
    nontarget_scores = np.asarray(nontarget_scores)
    target_term = np.log1p(np.exp(-target_scores))
    nontarget_term = np.log1p(np.exp(nontarget_scores))
    return float(0.5 * (np.mean(target_term) + np.mean(nontarget_term)) / np.log(2))


def write_metrics(score_path, metrics_path):
    data = np.genfromtxt(score_path, dtype=str)
    labels = data[:, 3]
    scores = data[:, 2].astype(np.float64)
    bona = scores[labels == "bonafide"]
    spoof = scores[labels == "spoof"]
    eer, frr, far, thresholds = compute_eer(bona, spoof)
    mindcf, mindcf_threshold = compute_mindcf(frr, far, thresholds)
    cllr = compute_cllr(bona, spoof)
    text = (
        "CM SYSTEM\n"
        f"\ttrials\t\t= {len(scores)}\n"
        f"\tbonafide\t= {len(bona)}\n"
        f"\tspoof\t\t= {len(spoof)}\n"
        f"\tmin DCF\t\t= {mindcf:.9f}\n"
        f"\tmin DCF threshold\t= {mindcf_threshold:.9f}\n"
        f"\tEER\t\t= {eer * 100:.9f} %\n"
        f"\tCLLR\t\t= {cllr:.9f}\n"
    )
    Path(metrics_path).write_text(text, encoding="utf-8")
    print(text)


def main():
    args = parse_args()
    root = Path(args.asvspoof5_root)
    protocol = Path(args.protocol) if args.protocol else root / "ASVspoof5_protocols" / "ASVspoof5.eval.track_1.tsv"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "scores.txt"
    metrics_path = output_dir / "metrics.txt"

    print(f"Conda env Python: {os.sys.executable}")
    print(f"Device: {args.device}")
    print(f"Protocol: {protocol}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"SSL model path: {args.wav2vec_path}")

    trials = read_protocol(protocol)
    if args.random:
        import random as _random
        _random.seed(args.seed)
        _random.shuffle(trials)
    if args.limit is not None:
        trials = trials[: args.limit]
    file_index = build_file_index(root)
    missing_audio = [utt for utt, _ in trials if utt not in file_index]
    if missing_audio:
        message = f"{len(missing_audio)} protocol utterances are missing audio. First: {missing_audio[:5]}"
        if not args.skip_missing:
            raise FileNotFoundError(message)
        print(f"WARNING: {message}")
        trials = [(utt, label) for utt, label in trials if utt in file_index]

    already_scored = set()
    if score_path.exists():
        with open(score_path, "r", encoding="utf-8") as f:
            already_scored = {line.split()[0] for line in f if line.strip()}
        print(f"Resume: {len(already_scored)} utterances already scored.")

    todo = [(utt, label) for utt, label in trials if utt not in already_scored]
    print(f"Trials: {len(trials)} | indexed audio: {len(file_index)} | to score: {len(todo)}")
    if not todo:
        write_metrics(score_path, metrics_path)
        return

    model = load_model(args)
    with torch.inference_mode(), open(score_path, "a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(todo), args.batch_size), desc="Scoring"):
            batch_trials = todo[start : start + args.batch_size]
            waves = [load_audio(file_index[utt], args.max_samples, args.preemph) for utt, _ in batch_trials]
            x = torch.from_numpy(np.stack(waves)).to(args.device)
            scores = model(x)[:, 1].detach().cpu().numpy()
            for (utt, label), score in zip(batch_trials, scores):
                f.write(f"{utt} - {score:.10f} {label}\n")
            f.flush()

    write_metrics(score_path, metrics_path)


if __name__ == "__main__":
    main()
