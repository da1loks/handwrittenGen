# Attribution and licenses

## handwrittenGen

The project’s own code uses the [MIT license](LICENSE). The [original MIT copyright notice](licenses/XNotes-MIT.txt) for [XNotes](https://github.com/shardulvs/xnotes-android) by Shardul Vikram Singh is retained.

## Scrawler-open

[Scrawler-open](https://github.com/Levos06/Scrawler-open/tree/ed97ff135c8aee81236265cba5a3ec783ee60fab), Copyright 2026 Lev Ossadtchi. Revision `ed97ff135c8aee81236265cba5a3ec783ee60fab`. The [included Python subset](handwritten_gen/_scrawler) consists of the site denoiser, text model, style encoder and shared runtime. Its [Apache-2.0 license](handwritten_gen/_scrawler/LICENSE) and [original NOTICE](handwritten_gen/_scrawler/NOTICE) are preserved. handwrittenGen modified `common.py` to resolve paths from the local cache and check file size and SHA-256 before loading weights. The original NOTICE covers the full upstream distribution, including components absent here.

The original [site weights](https://huggingface.co/levossadtchi/Scrawler-open/tree/877ff5905a1d6fe4e2097d78c97046040ee15eae) are by Lev Ossadtchi under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Upstream licensing statement](https://github.com/Levos06/Scrawler-open#license). Downloaded files remain unmodified. The public adapter and reference have [separate license information](models/rank16-v3/LICENSE.md). The optional ONNX export merges LoRA changes into the denoiser and fixes the writer’s style.

## Example material

- [Training fixture](examples/synthetic.jsonl) is synthetic pen data generated with the unadapted site model and its public reference, with coordinates rounded. The reference was sourced from [Scrawler-open](https://github.com/Levos06/Scrawler-open/blob/ed97ff135c8aee81236265cba5a3ec783ee60fab/examples/ref_hwr200.npy), traced from [HWR200 by AntiplagiatCompany](https://huggingface.co/datasets/AntiplagiatCompany/HWR200), Apache-2.0. The source reference is downloaded by the optional fixture generator only.
- [Editable example](examples/note.xnote) and [preview](examples/preview.svg) were generated with the included Rank 16 v3 adapter. The preview uses a cropped view of the generated page.
- The example trajectories, note, preview and GIFs are supplied by handwrittenGen contributors under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original private training notes are excluded.
