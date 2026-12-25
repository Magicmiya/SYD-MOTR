# SYD-MOTR

## 📖 Overview

> **SYD-MOTR** is an online, end-to-end multi-object tracker. It uses a shared memory of past observations to discover new objects and maintain the identities of existing tracks.
>
> - **Unified Temporal-based Query Generator (UQG)** builds detection and track queries from the same memory. Each branch uses its own temporal slots to encode how recent each observation is.
> - **Role-Decoupled Self-Attention (RDSA)** lets track queries read evidence from detection queries before a separate masked attention step suppresses duplicates.
> - **Look-Again Memory (LAM)** uses decoded boxes and query states to revisit image features and store observations for future frames.

![Overall structure](assets/overview.png)

Follow **ID 7** (yellow) as the dancers cross in DanceTrack-val 0035. After the crossing, the model without RDSA follows a different dancer with ID 7. SYD-MOTR keeps ID 7 on the original dancer.

![DanceTrack 0035. Predicted tracks above and ID 7 image cross-attention below, comparing the model without RDSA on the left with SYD-MOTR on the right.](assets/demo.gif)

The top row shows the predicted tracks. The bottom row shows where the ID 7 query attends in decoder layer 4. The dashed box marks the original dancer. Both models use up to seven past observations in this comparison.

[1080p video](assets/demo.mp4) · [Demo details](docs/reproduction.md#tracking-and-attention-demo)

## 🔥 News

- **2026.12.25** 🚀 We have released the inference code and checkpoints for DanceTrack, SportsMOT, and BFT, along with the script for measuring tracking speed. We will make additional configurations and related files available after the paper is accepted.

## 👀 Performance

We evaluate each checkpoint on the corresponding test set.

### DanceTrack

| **Methods**  | **HOTA $\uparrow$** | **DetA $\uparrow$** | **AssA $\uparrow$** | **MOTA $\uparrow$** | **IDF1 $\uparrow$** |       **checkpoint**        |
| :----------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :-------------------------: |
| **SYD-MOTR** |        76.2         |        83.1         |        70.0         |        92.6         |        82.5         | [Google][DanceTrack-google] |

### SportsMOT

| **Methods**  | **HOTA $\uparrow$** | **DetA $\uparrow$** | **AssA $\uparrow$** | **MOTA $\uparrow$** | **IDF1 $\uparrow$** |       **checkpoint**       |
| :----------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :------------------------: |
| **SYD-MOTR** |        74.9         |        83.8         |        67.1         |        93.9         |        79.8         | [Google][SportsMOT-google] |

### BFT

| **Methods**  | **HOTA $\uparrow$** | **DetA $\uparrow$** | **AssA $\uparrow$** | **MOTA $\uparrow$** | **IDF1 $\uparrow$** |    **checkpoint**    |
| :----------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :-----------------: | :------------------: |
| **SYD-MOTR** |        76.1         |        73.0         |        79.6         |        82.2         |        89.3         | [Google][BFT-google] |

## 🔧 Quick Start

- See **[Installation]** for environment setup and instructions on building the CUDA extension.
- See **[Dataset preparation]** for the dataset layout and BFT conversion commands.
- See **[Checkpoints]** and **[Inference and evaluation]** to reproduce the test results above or run validation.
- See **[Speed benchmark]** to reproduce the **38.6 FPS** result on DanceTrack-test with an RTX 4090.
- See **[Code guide]** for the UQG, RDSA, and LAM implementations.

If you need additional checkpoints, training logs, or other materials to reproduce our results, please contact the authors.

## :tada: Acknowledgements

This project builds on [TAQ-MOTR] and [MeMOTR]. It incorporates components from [RT-DETRv2], [MOTR], [DETR], [Deformable-DETR], [DAB-DETR], and [TrackEval]. We thank the contributors of these excellent codebases.

## License

Original SYD-MOTR code and checkpoints are licensed under the [MIT + No Capture License (MITNC-1.1)](LICENSE).
Third-party components retain their [respective licenses](docs/THIRD_PARTY_LICENSES.txt).

## Citation

Our paper *Synergistic yet Decoupled Query Evolution for Multi-Object Tracking* is currently under review. BibTeX will be added once it is available.

[DanceTrack-google]: https://drive.google.com/file/d/1296BbNbL38LNq8idlAzDc2QadSwP1NLq/view?usp=sharing
[SportsMOT-google]: https://drive.google.com/file/d/1cmFjHfjWXVX-ol0nr104oHl4l0hwC9HP/view?usp=sharing
[BFT-google]: https://drive.google.com/file/d/1_-teFYSeLR_BwZp__eo5gEB6tlhAtp8s/view?usp=sharing
[TAQ-MOTR]: https://github.com/Magicmiya/TAQ-MOTR
[MeMOTR]: https://github.com/MCG-NJU/MeMOTR
[RT-DETRv2]: https://github.com/zheli-hub/RT-DETRv2
[MOTR]: https://github.com/megvii-research/MOTR
[DETR]: https://github.com/facebookresearch/detr
[Deformable-DETR]: https://github.com/fundamentalvision/Deformable-DETR
[DAB-DETR]: https://github.com/IDEA-Research/DAB-DETR
[TrackEval]: https://github.com/JonathonLuiten/TrackEval
[Installation]: docs/reproduction.md#installation
[Dataset preparation]: docs/reproduction.md#dataset-preparation
[Checkpoints]: docs/reproduction.md#checkpoints
[Inference and evaluation]: docs/reproduction.md#inference-and-evaluation
[Speed benchmark]: docs/reproduction.md#timing-protocol
[Code guide]: docs/reproduction.md#code-guide
