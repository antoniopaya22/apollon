<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Apollon logo">
</p>

<h1 align="center">Apollon</h1>

<p align="center">
  <b>A robust defence system against adversarial machine learning attacks in intrusion detection systems</b>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.cose.2023.103546"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.cose.2023.103546-0E7490" alt="DOI"></a>
  <a href="https://doi.org/10.1016/j.cose.2023.103546"><img src="https://img.shields.io/badge/Computers%20%26%20Security-vol.%20136%20(2024)-4D7C0F" alt="Journal"></a>
  <a href="https://doi.org/10.5281/zenodo.25534215"><img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25534215-1682D4" alt="Zenodo"></a>
  <a href="https://github.com/antoniopaya22/apollon/actions/workflows/ci.yml"><img src="https://github.com/antoniopaya22/apollon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://antoniopaya22.github.io/apollon/"><img src="https://img.shields.io/badge/docs-online-3F51B5" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12%20|%203.13-3776AB?logo=python&logoColor=white" alt="Python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center">
  <a href="https://antoniopaya22.github.io/apollon/">Documentation</a> ·
  <a href="https://antoniopaya22.github.io/apollon/getting-started/quickstart/">Quickstart</a> ·
  <a href="https://antoniopaya22.github.io/apollon/experiments/">Experiments</a> ·
  <a href="https://doi.org/10.1016/j.cose.2023.103546">Paper</a> ·
  <a href="#citation">Cite</a> ·
  <a href="README.es.md">Español</a>
</p>

<p align="center">
  <a href="https://antoniopaya22.github.io/apollon/"><img src="docs/assets/screenshot-home.png" alt="Apollon documentation site: every request is answered by the classifier with the highest Thompson draw" width="860"></a>
</p>

---

Official implementation of **[Apollon: A robust defense system against Adversarial
Machine Learning attacks in Intrusion Detection Systems](https://doi.org/10.1016/j.cose.2023.103546)**,
*Computers & Security*, vol. 136, 103546 (2024).

Machine-learning intrusion detection systems can be evaded by attackers who query them,
learn their decision boundary and craft adversarial examples. **Apollon never gives the
attacker a fixed model to learn**: every request is answered by a classifier drawn from a
diverse pool by a per-cluster **Multi-Armed Bandit with Thompson sampling**. The
decision boundary that the attacker probes keeps changing, while the bandit favours the
classifiers that perform best on each kind of traffic, so detection of ordinary traffic
is not compromised.

```mermaid
flowchart LR
    R["Request"] --> K{"K-Means<br/>cluster"}
    K --> TS["Thompson sampling<br/>over Beta posteriors"]
    TS --> A["RF · DT · NB · LR · MLP<br/>trained per cluster"]
    A --> P["benign / attack"]
    P -. feedback .-> TS
```

## Installation

```bash
pip install "apollon-ids @ git+https://github.com/antoniopaya22/apollon"
# with the adversarial attacks (ZOO, HopSkipJump)
pip install "apollon-ids[attacks] @ git+https://github.com/antoniopaya22/apollon"
```

Python 3.10 or newer. See the [installation guide](https://antoniopaya22.github.io/apollon/getting-started/installation/)
for development installs.

## Quickstart

Three separate paths. Each one tells you something different.

**1. See it work, on synthetic data (seconds, no download).**

```bash
apollon demo
```

```text
synthetic: 20 features, 3500 train (20.2% attacks), 1500 test (20.2% attacks)

Apollon on synthetic traffic
----------------------------
accuracy             0.9587
detection_rate       0.8086
f1                   0.8877
false_positive_rate  0.0033
roc_auc              0.9026

Arm selection: RF 79%, DT 1%, NB 0%, LR 19%, MLP 0%
```

Output from a clean `python:3.12-slim` container (apollon-ids 2.0.0, commit `be43761`). It shows that the
installation works and that the bandit spreads requests across the pool. It does **not** reproduce the paper: the
data is synthetic and there is no attacker.

**2. Use it on a real dataset.** Download one of the [supported datasets](https://antoniopaya22.github.io/apollon/guide/datasets/), then:

```python
from apollon import ApollonMAB
from apollon.data import prepare
from apollon.metrics import evaluate, format_metrics

data = prepare("cic-ids2017", ["data/CIC-IDS2017/"])     # raw CSVs -> scaled split
model = ApollonMAB(random_state=0).fit(data.X_train, data.y_train)

pred, arms = model.predict(data.X_test, return_arms=True)  # one Thompson draw per request
print(format_metrics(evaluate(data.y_test, pred)))
model.update(data.X_test[:100], data.y_test[:100])         # learn from analyst feedback
```

Or from the command line:

```bash
apollon prepare  --dataset cic-ids2017 --raw data/CIC-IDS2017 --out data/cic17.npz
apollon train    --data data/cic17.npz --out models/cic17.joblib
apollon evaluate --data data/cic17.npz --model models/cic17.joblib
apollon attack   --data data/cic17.npz --model models/cic17.joblib --attack hsja --setting direct
```

**3. Reproduce the paper.** Follow [Reproduce the experiments](https://antoniopaya22.github.io/apollon/experiments/reproduce/):
datasets, attacks and the exact settings. Compare your numbers with [the reported results](https://antoniopaya22.github.io/apollon/experiments/results/).
If you run it, please [tell us what you got](https://github.com/antoniopaya22/apollon/issues/new/choose), including where it diverged.

## Features

- **Moving-target defence**: Thompson sampling over a diverse classifier pool, trained
  per K-Means cluster of traffic.
- **Online learning**: analyst feedback updates the Beta posteriors (`update`).
- **Scikit-learn API**: `fit`, `predict`, `predict_proba`, `get_params`; any
  scikit-learn classifier can join the pool.
- **Dataset loaders** for CIC-IDS2017, CSE-CIC-IDS2018 and CIC-DDoS2019 with the
  preprocessing of the paper.
- **Adversarial evaluation** with ZOO and HopSkipJump (ART), in direct and transfer
  settings, keeping functional features fixed.
- **Command line interface**, fixed seeds, tests and continuous integration.

## Repository layout

```text
src/apollon/        the package: ApollonMAB, classifier pool, data, attacks, metrics, CLI
tests/              unit and end-to-end tests on synthetic data
docs/               documentation site (MkDocs Material)
examples/           runnable examples
research/           original notebooks, scripts and recorded outputs of the paper
```

## Documentation

Full documentation at **https://antoniopaya22.github.io/apollon/**: how Apollon works,
datasets, training, adversarial evaluation, experiments, command line and API reference.
To build it locally: `pip install -e ".[docs]" && mkdocs serve`.

## Citation

If you use Apollon in your research, please cite:

```bibtex
@article{paya2024apollon,
  title   = {Apollon: A robust defense system against Adversarial Machine Learning attacks in Intrusion Detection Systems},
  author  = {Pay{\'a}, Antonio and Arroni, Sergio and Garc{\'i}a-D{\'i}az, Vicente and G{\'o}mez, Alberto},
  journal = {Computers \& Security},
  volume  = {136},
  pages   = {103546},
  year    = {2024},
  doi     = {10.1016/j.cose.2023.103546}
}
```

To cite the software itself, use its Zenodo DOI, which always points to the latest version:
[10.5281/zenodo.25534215](https://doi.org/10.5281/zenodo.25534215).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache License 2.0](LICENSE).
