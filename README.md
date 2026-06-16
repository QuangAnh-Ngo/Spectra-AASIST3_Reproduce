---
license: apache-2.0
tags:
  - audio
  - anti-spoofing
  - audio-deepfake-detection
  - speech
  - asvspoof
  - wav2vec2
  - aasist
  - kan
---

# Spectra-AASIST3 Reproduction

Repo nay chua model Spectra-AASIST3 va script chay lai inference/evaluation tren
ASVspoof5 Track 1 eval bang checkpoint pretrained `model.safetensors`.

Model dung frontend wav2vec 2.0 XLS-R-300M de trich embedding, sau do dua qua
MLP bridge va KAN-AASIST backend. Output la 2 logits; logit o index `1` duoc
dung lam score bona fide, nghia la score cang cao thi audio cang giong that.

## Duong Dan Mac Dinh

Script trong repo da dat san duong dan theo may hien tai:

```text
Repo:                    D:\BK\Speech\Spectra-AASIST3
Paper:                   D:\BK\Speech\Spectra-AASIST3\2408.17352v1.pdf
Checkpoint:              D:\BK\Speech\Spectra-AASIST3\model.safetensors
ASVspoof5 root:          D:\BK\Speech\ASVspoof5
Local wav2vec directory: D:\BK\Speech\pretrained_models_wav2vec
Conda env:               spectra_aasist3_eval
```

Neu dat du lieu o vi tri khac, truyen lai bang tham so cua `eval_asvspoof5.py`.

## Paper Va Moc Ket Qua

File paper local:

```text
2408.17352v1.pdf
```

Paper nay la bai AASIST3 cho ASVspoof 2024. Ket qua chinh trong paper duoc bao
cao cho ASVspoof 2024 CM track:

| Condition | Model | t-DCF | EER |
|---|---:|---:|---:|
| closed | AASIST3 | 0.5357 | 22.67 |
| open | ensemble | 0.1414 | 4.89 |

Ket qua ASVspoof5 khong nam trong bang paper. Moc ASVspoof5 cua checkpoint nay
den tu benchmark/README cua model:

| Dataset | Split | Trials | Target EER |
|---|---:|---:|---:|
| ASVspoof5 Track 1 | eval | 680,774 | 15.09% |

De tai hien moc nay can du toan bo audio eval tuong ung voi protocol
`ASVspoof5.eval.track_1.tsv`.

## Tao Moi Truong Conda

Moi truong rieng cho repo nay la `spectra_aasist3_eval`, khai bao trong
`environment_asvspoof5.yml`.

Tao moi:

```powershell
cd D:\BK\Speech\Spectra-AASIST3
conda env create -f environment_asvspoof5.yml
```

Kich hoat:

```powershell
conda activate spectra_aasist3_eval
```

Hoac chay truc tiep Python cua env:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe
```

Kiem tra nhanh:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe -c "import torch, transformers, safetensors; print(torch.__version__, torch.cuda.is_available()); print(transformers.__version__)"
```

Ky vong:

```text
torch 1.13.1
CUDA available: True
transformers 4.33.3
```

Neu conda tren Windows gap loi SSL certificate khi tao env, co the chay tam trong
PowerShell:

```powershell
$env:CONDA_SSL_VERIFY='false'
conda env create -f environment_asvspoof5.yml
```

Chi dung bien nay khi may dang bi loi chung chi noi bo/proxy.

## Chuan Bi Dataset ASVspoof5

Script mac dinh doc:

```text
D:\BK\Speech\ASVspoof5\ASVspoof5_protocols\ASVspoof5.eval.track_1.tsv
D:\BK\Speech\ASVspoof5\flac_E_*\flac_E_eval\*.flac
```

Protocol eval co 680,774 trials. Truoc khi chay full, nen kiem tra du file:

```powershell
@'
from pathlib import Path
root = Path(r"D:\BK\Speech\ASVspoof5")
protocol = root / "ASVspoof5_protocols" / "ASVspoof5.eval.track_1.tsv"
index = {p.stem for p in root.glob("flac_E_*/flac_E_eval/*.flac")}
missing = []
total = 0
with open(protocol, encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if len(parts) < 9:
            continue
        total += 1
        if parts[1] not in index:
            missing.append(parts[1])
print("protocol trials:", total)
print("indexed flac:", len(index))
print("missing:", len(missing))
print("first missing:", missing[:10])
'@ | D:\Anaconda\envs\spectra_aasist3_eval\python.exe -
```

Neu `missing` khac 0, full reproduction se khong khop benchmark. Co the van
chay subset bang `--skip-missing`, nhung ket qua chi la kiem tra pipeline, khong
phai ket qua chinh thuc.

## Cach Scoring Duoc Tai Lap

`eval_asvspoof5.py` thuc hien pipeline sau:

1. Doc audio FLAC 16 kHz mono.
2. Ap dung pre-emphasis he so `0.97` tren waveform day du.
3. Lay deterministic first-window dai `64,600` samples; neu audio ngan hon thi
   tile-repeat roi cat.
4. Chay model bang checkpoint `model.safetensors`.
5. Lay logit bona fide o index `1` lam score.
6. Tinh EER, min DCF va CLLR tu score file.

Luu y ve thu muc wav2vec local:

```text
D:\BK\Speech\pretrained_models_wav2vec
```

Neu `config.json` trong thu muc nay la WavLM, script se tu canh bao va dung cau
hinh offline Wav2Vec2/XLS-R-300M phu hop checkpoint. Trong so SSL van duoc load
tu `model.safetensors`, dung voi checkpoint pretrained.

## Chay Smoke Test

Smoke test chay vai dong dau cua protocol de kiem tra env, checkpoint va forward:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe eval_asvspoof5.py `
  --limit 25 `
  --skip-missing `
  --batch-size 2 `
  --output-dir .eval_results\asvspoof5_smoke_25
```

Output:

```text
.eval_results\asvspoof5_smoke_25\scores.txt
.eval_results\asvspoof5_smoke_25\metrics.txt
```

Smoke test chi xac nhan pipeline chay dung, khong dung de so sanh paper/benchmark.

## Chay 100 Mau Random (Quick Check)

De kiem tra nhanh tren 100 mau ngau nhien lay tu protocol:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe eval_asvspoof5.py `
  --skip-missing `
  --batch-size 24 `
  --limit 100 `
  --random `
  --output-dir .eval_results\asvspoof5_smoke_random
```

`--seed 42` la mac dinh. Truyen `--seed <so>` de lay bo mau khac. Ket qua o
`.eval_results\asvspoof5_smoke_random\` khong the so sanh benchmark vi chi la
subset nho.

## Chay Full Eval ASVspoof5

Khi dataset da du 680,774 audio/trials:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe eval_asvspoof5.py `
  --batch-size 24 `
  --output-dir .eval_results\asvspoof5_eval_full
```

Ket qua duoc ghi vao:

```text
.eval_results\asvspoof5_eval_full\scores.txt
.eval_results\asvspoof5_eval_full\metrics.txt
```

`scores.txt` co format:

```text
utt_id - bona_fide_score label
```

Vi du:

```text
E_0004993854 - 0.9677951336 bonafide
```

`metrics.txt` co format:

```text
CM SYSTEM
        trials          = ...
        bonafide        = ...
        spoof           = ...
        min DCF         = ...
        EER             = ... %
        CLLR            = ...
```

## Resume Khi Bi Ngat

Script tu resume theo `scores.txt`. Neu chay lai cung `--output-dir`, nhung
utterance da co score se duoc bo qua:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe eval_asvspoof5.py `
  --batch-size 24 `
  --output-dir .eval_results\asvspoof5_eval_full
```

Muon chay lai tu dau, xoa output directory tuong ung.

## Chay Tren Phan Audio Hien Co

Neu dataset local chua du nhung van muon chay tren phan da giai nen:

```powershell
D:\Anaconda\envs\spectra_aasist3_eval\python.exe eval_asvspoof5.py `
  --skip-missing `
  --batch-size 24 `
  --output-dir .eval_results\asvspoof5_eval_available
```

Ket qua nay khong the so sanh truc tiep voi EER 15.09% vi thieu trial.

## Tham So Huu Ich

```text
--asvspoof5-root   Root dataset ASVspoof5.
--protocol         Protocol TSV khac neu khong dung mac dinh.
--wav2vec-path     Thu muc pretrained wav2vec/WavLM local.
--checkpoint       File model.safetensors.
--output-dir       Noi ghi scores.txt va metrics.txt.
--batch-size       Batch size inference.
--limit            Chi chay N dong dau protocol, dung cho smoke test.
--random           Shuffle ngau nhien truoc khi ap dung --limit.
--seed             Random seed cho --random (mac dinh: 42).
--skip-missing     Bo qua trial thieu audio.
--device           cuda hoac cpu.
```

## License

Apache-2.0. Checkpoint/model goc duoc lay theo thong tin repository
`lab260/Spectra-AASIST3`.
