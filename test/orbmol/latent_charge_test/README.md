# OrbMol-v2 latent charge analysis

OrbMol-v2 の内部出力である `latent_charge` を取り出し、分子・イオン・電解質クラスター・金属錯体に対する挙動を観察するための検証用スクリプト集である。

本リポジトリは、技術記事「汎用NNP『OrbMol-v2』の潜在電荷（latent charge）の挙動を観察する」で使用する計算データの作成を目的とする。

## 目的

OrbMol-v2 は、各原子に対して `latent charge` と呼ばれる潜在的な電荷様量を予測し、それを長距離 Coulomb 相互作用の計算に用いる。

ただし、この `latent charge` は Mulliken 電荷、Hirshfeld 電荷、Bader 電荷、RESP 電荷のような既存の部分電荷を教師データとして学習した量ではない。エネルギー・力を再現する過程でモデル内部に現れる、総電荷制約付きの有効な原子中心量である。

本リポジトリでは、以下の点を観察する。

* `latent_charge` の総和が指定した総電荷に一致するか
* 対称分子で等価原子に近い値が割り当てられるか
* 極性分子で化学的直観と合う符号が現れるか
* NaCl/LiF/KBr の距離スキャンで、イオン解離極限に向かう挙動が見えるか
* 分子イオンや共鳴系で電荷非局在化らしい傾向が見えるか
* 電解質クラスターや金属錯体で、原子単位・group 単位の有効電荷分布がどのように見えるか
* `confidence` 出力がどのような分布を持つか

## 注意

`latent_charge` は「正しい部分電荷」ではない。

これは、部分電荷として教師あり学習された値ではなく、OrbMol-v2 が Coulomb 項に接続された内部表現として出力する量である。そのため、既存の population analysis の代替として無条件に使うべきではない。

本リポジトリでは、`latent_charge` を以下のように扱う。

> 既存の部分電荷ではなく、総電荷制約と Coulomb 相互作用に接続された、学習済みモデルの有効な内部量。

## 内容

```text
orbmol_latent_charge_article/
├── README.md
├── requirements.txt
├── systems.csv
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_run_orbmol_latent_charges.py
│   ├── 02_plot_charge_summaries.py
│   ├── 03_make_alkali_halide_scans.py
│   └── 04_xtb_reference_charges_optional.py
└── structures/
    ├── sanity/
    ├── polar/
    ├── ions/
    ├── scans/
    ├── electrolytes/
    └── metal_complexes/
```

## 対象系

`systems.csv` に各構造、総電荷、スピン多重度、カテゴリ、group 指定を記載している。

主なカテゴリは以下である。

```text
sanity:
  H2, N2, CH4, C6H6, CO2

polar:
  HF, HCl, H2O, NH3, CH3Cl, CH3OH, CH3CN

ions:
  NH4+, H3O+, OH-, acetate-, nitrate-, carbonate2-

scan:
  LiF, NaCl, KBr の距離スキャン

electrolytes:
  Li+(H2O)n, Cl-(H2O)n, Li+(DME)n

metal:
  ferrocene, ferrocenium, TiCl4, ZrCl4,
  Cp2ZrCl2, Cp2ZrMe+, Cp2ZrMe(ethylene)+
```

金属錯体の構造は厳密な最適化構造ではなく、OrbMol-v2 の出力を観察するための初期検証用構造である。

## 環境構築

Python 3.12 系を想定する。

CPU 実行のみであれば、通常は以下でよい。

```bash
python -m pip install -r requirements.txt
```

GPU 実行を行う場合は、環境に合った PyTorch を先に導入することを推奨する。

例として、CUDA 13.0 対応 PyTorch を用いる場合は以下のようにする。

```bash
python -m pip install torch \
  --index-url https://download.pytorch.org/whl/cu130

python -m pip install orb-models pandas numpy matplotlib ase scipy tqdm
```

RDKit を使って追加の構造生成や SMILES 処理を行う場合のみ、必要に応じて導入する。

```bash
python -m pip install rdkit
```

## WSL2 + RTX 50 系 GPU での注意

WSL2 上で RTX 5070 Ti などの Blackwell GPU を使う場合、PyTorch だけでなく、OrbMol-v2 の近傍リスト構築で使われる NVIDIA Warp も GPU を認識している必要がある。

まず PyTorch 側を確認する。

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("arch list:", torch.cuda.get_arch_list())

x = torch.randn(64, 64, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("matmul ok:", y.shape)
PY
```

`arch list` に `sm_120` が含まれ、`matmul ok` が出れば PyTorch 側は動作している。

次に Warp 側を確認する。

```bash
python - <<'PY'
import torch
import warp as wp

wp.init()
print("warp devices:", wp.get_devices())
print("warp from torch cuda:0:", wp.device_from_torch(torch.device("cuda:0")))
PY
```

WSL2 で Warp が `CUDA driver not available` になる場合は、`/usr/lib/wsl/lib` を `LD_LIBRARY_PATH` の先頭に置く。

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

conda 環境ごとに永続化したい場合は、以下のようにする。

```bash
conda activate orb312

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"

cat > "$CONDA_PREFIX/etc/conda/activate.d/wsl_cuda.sh" <<'SH'
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
SH
```

この設定後、再度 `wp.get_devices()` に `cuda:0` が出ることを確認する。

## 環境確認

```bash
python scripts/00_check_env.py
```

確認項目は以下である。

* Python
* platform
* PyTorch
* CUDA
* ASE
* orb_models
* NumPy
* pandas
* matplotlib

## 実行方法

最初は 5 系のみで smoke test を行う。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_smoke_gpu \
  --device cuda \
  --limit 5
```

CPU で実行する場合は以下である。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_smoke_cpu \
  --device cpu \
  --limit 5
```

距離スキャンのみを実行する。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_scans_gpu \
  --category scan \
  --device cuda
```

極性分子のみを実行する。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_polar_gpu \
  --category polar \
  --device cuda
```

分子イオンのみを実行する。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_ions_gpu \
  --category ions \
  --device cuda
```

全件実行する。

```bash
python scripts/01_run_orbmol_latent_charges.py \
  --systems systems.csv \
  --outdir results_all_gpu \
  --device cuda
```

## 出力

実行後、指定した `outdir` に以下が出力される。

```text
systems_summary.csv
atom_latent_charges.csv
group_charges.csv
atom_confidence_vectors.csv
run_metadata.json
```

### systems_summary.csv

構造ごとの概要を記録する。

主な列は以下である。

```text
system_id
category
charge
spin
n_atoms
energy_eV
grad_force_rms_eV_A
force_rms_eV_A
latent_charge_sum
charge_sum_error
confidence_mean
confidence_std
confidence_min
confidence_max
```

### atom_latent_charges.csv

原子ごとの `latent_charge`、座標、力、confidence の要約統計を記録する。

主な列は以下である。

```text
system_id
category
charge
spin
energy_eV
atom_index
element
x
y
z
latent_charge
grad_force_x_eV_A
grad_force_y_eV_A
grad_force_z_eV_A
confidence_mean
confidence_std
confidence_min
confidence_max
```

`force_x_eV_A` などの列は、互換性のために `grad_force_x_eV_A` の alias として保存している。独立に取得した別の力ではない。

### group_charges.csv

`systems.csv` の `group_spec` に基づき、官能基・配位子・溶媒和殻などの group charge を記録する。

金属錯体では、単一原子の電荷よりも group charge として読む方が安全である。

### atom_confidence_vectors.csv

OrbMol-v2 の `confidence` 出力を、原子ごとの 50 次元ベクトルとして保存する。

`confidence_mean` は多くの場合 `1/50 = 0.02` 付近になるため、解析指標としては情報量が小さい。代わりに、`confidence_max`、`confidence_std`、`confidence_argmax`、`confidence_entropy` などを見ることを推奨する。

## 作図

```bash
python scripts/02_plot_charge_summaries.py \
  --results results_all_gpu \
  --figures figures_all_gpu
```

距離スキャンだけを作図する場合は以下である。

```bash
python scripts/02_plot_charge_summaries.py \
  --results results_scans_gpu \
  --figures figures_scans_gpu
```

## confidence の追加解析例

50 次元 confidence ベクトルの和、argmax、エントロピーを確認する。

```bash
python - <<'PY'
import numpy as np
import pandas as pd

vec = pd.read_csv("results_smoke_gpu/atom_confidence_vectors.csv")
conf_cols = [c for c in vec.columns if c.startswith("confidence_")]

P = vec[conf_cols].to_numpy(float)
eps = 1e-12

vec["confidence_sum"] = P.sum(axis=1)
vec["confidence_argmax"] = P.argmax(axis=1)
vec["confidence_entropy"] = -(P * np.log(P + eps)).sum(axis=1)
vec["confidence_effective_bins"] = np.exp(vec["confidence_entropy"])

print(
    vec[[
        "system_id", "atom_index", "element",
        "confidence_sum", "confidence_argmax",
        "confidence_entropy", "confidence_effective_bins"
    ]].to_string(index=False)
)
PY
```

## NaCl 距離スキャンで見るべき点

OrbMol-v2 の learnable electrostatics を観察するうえで、NaCl dimer の距離スキャンは最も重要な検証対象の一つである。

見るべき点は以下である。

* Na 側の `latent_charge` が正になるか
* Cl 側の `latent_charge` が負になるか
* 距離を伸ばしたときに ±1 に近づくか
* エネルギー曲線が長距離 Coulomb 相互作用らしい形を示すか
* `confidence_max` や `confidence_entropy` が距離とともに変化するか

## 既知の注意点

### 1. latent charge は部分電荷ではない

`latent_charge` は既存の部分電荷を教師として学習した値ではない。Mulliken、Hirshfeld、Bader、RESP などと直接比較する場合は、「正解との比較」ではなく、「別定義の電荷との対応を見る参照」として扱うべきである。

### 2. confidence_mean はほぼ一定になりやすい

OrbMol-v2 の `confidence` は 50 次元ベクトルとして得られる。ベクトル和が 1 に近い場合、平均値は `1/50 = 0.02` 付近になり、分子や原子による違いをほとんど反映しない。

### 3. force 列は grad_forces 由来である

OrbMol-v2 v0.7.0 の `predict()` では、力に対応する出力が `grad_forces` として得られた。本スクリプトではこれを `grad_force_*` として保存し、互換性のため `force_*` 列にも同じ値を保存している。

### 4. 金属錯体の原子電荷解釈は慎重に行う

金属錯体では、形式電荷、酸化数、共有結合性、配位子非無垢性、スピン状態が絡むため、金属原子単体の `latent_charge` を酸化数のように読むべきではない。Zr、Cp、アルキル、オレフィンなどの group charge として眺める方が安全である。

## 参考リンク

* Orbital Materials / orb-models
  https://github.com/orbital-materials/orb-models

* OrbMol-v2 model card
  https://huggingface.co/Orbital-Materials/orbmol-v2

* NVIDIA ALCHEMI Toolkit-Ops
  https://github.com/NVIDIA/nvalchemi-toolkit-ops

* NVIDIA Warp
  https://github.com/NVIDIA/warp

## ライセンス

このリポジトリに含まれる検証スクリプトと手作業で作成した構造ファイルは、特に断りがない限り MIT License として公開することを想定している。

ただし、OrbMol-v2、orb-models、PyTorch、ASE、NVIDIA Warp、nvalchemi-toolkit-ops などの外部ソフトウェアおよびモデル重みは、それぞれの配布元のライセンスに従う。
