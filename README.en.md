# handwrittenGen

[Русский](README.md) · [Sample text](examples/note.txt) · [Static preview](examples/preview.svg) · [Editable note](examples/note.xnote)

Local Russian handwriting synthesis with editable pen strokes, a ready Rank 16 v3 adapter and a training pipeline for new writers.

![Writing animation](docs/assets/writing.gif)

The repository includes the personal Rank 16 v3 adapter, its reference line, SVG and `.xnote` export, blind comparison tools and an ONNX exporter for Android. The supplied reference line is `Доказательство через таблицу истинности`.

## Quick start

Use Python 3.11 or newer. Install a CUDA build of PyTorch first when NVIDIA acceleration is available.

```bash
git clone https://github.com/da1loks/handwrittenGen.git
cd handwrittenGen
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m handwritten_gen.weights
python -m handwritten_gen.write examples/note.txt out/first \
  --data models/rank16-v3 \
  --adapter models/rank16-v3/best.pt \
  --keep-lines
```

The weights command downloads and verifies five [Scrawler-open site](https://huggingface.co/levossadtchi/Scrawler-open) checkpoints, about 95 MB in total. Generation and training then run offline. The output contains `note.svg`, `note.xnote`, `ink.json` and `readback.json`.

## Open the example in XNotes

Install [XNotes for Android](https://github.com/shardulvs/xnotes-android) from the [latest release](https://github.com/shardulvs/xnotes-android/releases/latest). In XNotes, press **Choose folder**, select the notes folder, copy [examples/note.xnote](examples/note.xnote) there and open `note` from the list. The example contains 126 editable strokes and 9,690 points.

![Pen movements close up](docs/assets/detail.gif)

Both GIFs replay strokes from the sample note. The playback speed is for display only.

## Model size

| Component | Parameters |
| --- | ---: |
| Base trajectory generator | 25,307,715 |
| Trainable Rank 16 LoRA | 268,288 |
| Text planner | 3,370,241 |
| Reference style encoder | 1,818,688 |
| **Generation path** | **30,764,932** |
| OCR recognizer | 9,883,754 |
| Style assessor | 1,752,896 |
| **Full desktop path** | **42,401,582** |

The adapter contains 268,288 trainable parameters in 18 tensors and occupies 1,078,373 bytes.

## Benchmarks

The common input is `Сегодня изучаем движение тела.` with 30 characters and 506 planned points. The timings cover eight denoising steps only.

| Device | Runtime | Median |
| --- | --- | ---: |
| NVIDIA GeForce RTX 3060 Laptop GPU | PyTorch CUDA | **314.42 ms** |
| Xiaomi Pad 7, Android 16 | ONNX Runtime, four CPU threads | **7,968.96 ms** |

The table reports five runs after two warmups. The complete seven-line example took **14.17 s** on the RTX 3060 Laptop GPU, including interpreter startup, loading, 20 steps with six candidates per line, OCR and export. This is the median of three fresh processes. See [measurements and commands](benchmarks/README.md).

## Tests and quality

All 52 unit tests passed locally. Run `python -m unittest discover -s tests` without downloading the base weights. On [36 Russian phrases](benchmarks/phrases.txt) the desktop recognizer matched 32/36 selected lines at 20 steps with a possible retry, and 16/36 first attempts at 8 steps. This is an internal check using the same recognizer that helps select the writing. Review numbers, units and ё carefully.

## Train a writer

Use consented, transcribed pen strokes. The [training guide](docs/training.md) covers dataset preparation, Rank 16 continuation and blind review.

```bash
python -m handwritten_gen.dataset examples/synthetic.jsonl out/lines
python -m handwritten_gen.train out/lines out/adapter --rank 16 --batch 2 --coverage --steps 4 --every 2
python -m handwritten_gen.write examples/note.txt out/mine --data out/lines --adapter out/adapter/best.pt
```

## License

The handwrittenGen code is [MIT](LICENSE). The included Scrawler-open subset keeps its [Apache-2.0 license](handwritten_gen/_scrawler/LICENSE). The base weights, Rank 16 v3 adapter and reference line are [CC BY-NC 4.0](models/rank16-v3/LICENSE.md). See [NOTICE.md](NOTICE.md). Use handwriting only with the writer's consent. Do not impersonate a writer or forge signatures, documents or exam work.
