# Gabor filters: from 1946 to RF I/Q

A tutorial in four chapters. It follows Gabor functions from Dennis Gabor's 1946 theory of communication, through 2D computer vision, to 1D filtering of RF I/Q data and of real IF signals. Every figure is produced by a script you can rerun and tweak.

| Chapter | Script | Covers |
|---|---|---|
| [1. Dennis Gabor and the elementary signal](chapters/01_history.md) | `scripts/01_history.py` | the 1946 paper, the Gabor atom, the uncertainty relation |
| [2. 2D Gabor filters in computer vision](chapters/02_gabor_2d_vision.md) | `scripts/02_gabor_2d_vision.py` | V1 simple cells, real vs complex, texture segmentation, OpenCV vs scikit-image |
| [3. 1D Gabor filters on I/Q data](chapters/03_gabor_1d_iq.md) | `scripts/03_gabor_1d_iq.py` | what comes out of a Gabor filter; coefficient vs response vs transform; TorchSig vs WiSig |
| [4. Gabor filters on a real IF signal](chapters/04_real_if.md) | `scripts/04_real_if.py` | complex-to-real conversion, mirror images, real vs complex filters |

[`GLOSSARY.md`](GLOSSARY.md) pins down the vocabulary (Gabor atom, filter, response, coefficient, transform, real IF signal). The chapters use those terms strictly.

## Setup

```bash
python3 -m venv venv          # already done if venv/ exists
source venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.14. TorchSig pulls in PyTorch, but only chapter 3 uses it, to simulate 802.11a frames.

### Data: WiSig (chapters 3 and 4)

Chapters 3 and 4 use the **SingleDay** subset of [WiSig](https://cores.ee.ucla.edu/downloads/datasets/wisig/) (about 1 GB zipped, 1.7 GB unzipped). Download it from the dataset page and put the file at `data/SingleDay.pkl`.

- WiSig is licensed CC BY-NC-SA 4.0 (non-commercial, share-alike). Cite: S. Hanna, S. Karunaratne, D. Cabric, "WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting," *IEEE Access* 10, 22808–22818 (2022), doi:10.1109/ACCESS.2022.3154790.
- The file is a Python pickle. `gabor.load_wisig()` loads it with an unpickler that only allows numpy arrays, so a tampered file can't run code.

## Running

```bash
source venv/bin/activate
python scripts/01_history.py
python scripts/02_gabor_2d_vision.py
python scripts/03_gabor_1d_iq.py
python scripts/04_real_if.py
```

Each script writes its figures to `figures/` and prints the numbers the chapter quotes.

## Layout

```
gabor.py            shared code: Gabor atoms and banks, complex-to-real conversion, loaders, plot style
scripts/            one script per chapter
chapters/           the tutorial text (markdown, embeds figures/)
figures/            generated PNGs
data/               WiSig (not committed)
```
