# Reproducing SYD-MOTR

[Back to the project overview](../README.md)

## Installation

Run all commands from the repository root. The reference environment uses Linux, Python 3.10.18, PyTorch 2.3.1, torchvision 0.18.1 and CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate SYD-MOTR
```

For GPU inference, build the CUDA extension and check that it imports successfully.

```bash
(cd module/nn/ops && bash make.sh)
python -c "import torch, MultiScaleDeformableAttention"
```

## Dataset preparation

Use the original JPEG frames. Place the dataset folders under `datasets/` or pass their parent directory to `main.py` with `--data-root`. The default layout below shows only the evaluation splits. You can supply just the benchmark and split you intend to run.

```text
datasets/
├── DanceTrack/
│   ├── test/<sequence>/img1/00000001.jpg
│   └── val/<sequence>/img1/00000001.jpg
├── SportMOT/
│   └── dataset/
│       ├── test/<sequence>/img1/000001.jpg
│       └── val/<sequence>/img1/000001.jpg
└── BFT/
    ├── test/<sequence>/img1/00000001.jpg
    └── val/<sequence>/img1/00000001.jpg
```

The SportsMOT folder is spelled `SportMOT/dataset`. For local scoring, each sequence also needs `gt/gt.txt` and `seqinfo.ini` alongside `img1/`. The single-class MOT evaluator uses the label `pedestrian` for all benchmarks, including birds in BFT.

For **BFT v1.5**, the [converter](../data/tools/gen_bft.py) reads numbered JPEGs in `BFT/test/<sequence>/` and annotations in `BFT/annotations_mot/test/<sequence>.txt`. It creates relative image links, MOT annotations and sequence metadata. Skip this step if the data already follows the layout above.

```bash
python data/tools/gen_bft.py --data_path datasets --splits test
```

Use `--splits val` to convert the validation split, or `--splits val test` for both. Add `--copy-images` if symbolic links are unavailable.

## Checkpoints

Click your benchmark below to find its Google Drive link in the README. Save the checkpoint in `checkpoints/` under its original filename and use the matching configuration.

| Benchmark | Configuration | Checkpoint |
|:--|:--|:--|
| [DanceTrack](../README.md#dancetrack) | [dancetrack.yaml](../configs/dancetrack.yaml) | `checkpoints/syd_motr_dancetrack.pth` |
| [SportsMOT](../README.md#sportsmot) | [sportsmot.yaml](../configs/sportsmot.yaml) | `checkpoints/syd_motr_sportsmot.pth` |
| [BFT](../README.md#bft) | [bft.yaml](../configs/bft.yaml) | `checkpoints/syd_motr_bft.pth` |

Each file contains only model parameters and buffers. Weights are distributed separately from Git.

After [setting up the environment](#installation), you can check that a checkpoint loads into the model on CPU without a dataset or the CUDA extension.

```bash
python main.py -C configs/dancetrack.yaml --check-only
```

## Inference and evaluation

From the repository root, run the command for your benchmark.

```bash
python main.py -C configs/dancetrack.yaml -M test --data-root datasets
python main.py -C configs/sportsmot.yaml  -M test --data-root datasets
python main.py -C configs/bft.yaml        -M test --data-root datasets
```

- **DanceTrack and SportsMOT** use hidden test annotations. Submit `outputs/DanceTrack/test/submission.zip` and `outputs/SportsMOT/test/submission.zip` to their respective evaluation servers.
- **BFT** includes test annotations. TrackEval runs locally. Find all five metrics, including MOTA, in `outputs/BFT/test/metrics/result/pedestrian_summary.txt`. The file `outputs/BFT/test/summary.json` reports HOTA, DetA, AssA, and IDF1.
- **Validation** uses `-M val` with the same YAML and checkpoint. See [validation and output files](#validation-and-output-files) for sequence selection, local scores and repeat runs.

## Accuracy protocol

Each sequence starts with an empty track set and identity counter 1. Inference processes every frame in order, including BFT frames with no labeled birds. The tracker receives images only. The evaluator reads ground truth after prediction.

| Dataset | Test sequences | Test frames | Validation sequences | Birth threshold | Miss limit |
|:--|--:|--:|--:|--:|--:|
| DanceTrack | 35 | 38,551 | 25 | 0.90 | 30 |
| SportsMOT | 150 | 94,835 | 45 | 0.80 | 60 |
| BFT | 36 | 5,838 | 25 | 0.75 | 30 |

- The accuracy pipeline decodes RGB images with Pillow, converts them to FP32 in [0, 1] and performs antialiased bilinear resizing. It targets a 768-pixel short side, caps the long side at 1536 and rounds dimensions down to multiples of 32. Both matrix multiplication and cuDNN TF32 are disabled.
- Track queries read up to 14 observations with Pair reuse. Ages 0 and 1 use the first temporal slot, ages 2 and 3 the second, and so on. Detection queries read up to seven observations, one per slot.
- Tracking uses a confidence threshold of 0.5. The early-removal threshold for a new track is 0.3. The writer exports active tracks with score at least 0.5 and area at least 100 square pixels in the original image.
- SportsMOT uses a one-pixel offset on the exported left and top coordinates. The writer already applies it. Submit the ZIP unchanged.

## Validation and output files

```bash
python main.py -C configs/dancetrack.yaml -M val --data-root datasets
python main.py -C configs/sportsmot.yaml  -M val --data-root datasets
python main.py -C configs/bft.yaml        -M val --data-root datasets
```

To inspect one sequence, select it with `-V`. The example below also uses a separate output folder. The program requires a new run directory to keep predictions from different runs separate.

```bash
python main.py -C configs/dancetrack.yaml -M val --data-root datasets \
  -V dancetrack0004 --output outputs/dance_sample
```

Use `--checkpoint /path/to/file.pth` to override the weight location. Choose the checkpoint for the selected benchmark. Use `--device cpu` for small diagnostic runs with the PyTorch reference operator. The paper measurements use the compiled CUDA operator.

By default, each run creates `outputs/<dataset>/<split>/`.

| Output | Contents |
|:--|:--|
| `result/<sequence>.txt` | One MOT-format text file for each sequence, including empty predictions |
| `submission.zip` | Full test run only. The ZIP contains the text files at its root |
| `summary.json` | Inference settings, frame counts and local scores when available |
| `metrics/result/pedestrian_summary.txt` | Combined TrackEval results for labeled splits |
| `metrics/result/pedestrian_detailed.csv` | Per-sequence and combined results for labeled splits |

On BFT-test, the reference scores are HOTA 76.127, DetA 72.988, AssA 79.572, MOTA 82.159, and IDF1 89.252. Compare the combined results with the [BFT table](../README.md#bft) at one decimal place. Validation, selected sequences and incomplete downloads are different evaluation sets. Use the frame counts above to check coverage. JPEG decoder versions and floating-point differences can change threshold crossings and later identity assignments.

## Timing protocol

The [speed script](../tests/efficiency/benchmark_forward.py) takes the **DanceTrack directory** as `--data-root`. The [accuracy entry point](../main.py) takes the **parent of the dataset folders**. Run the benchmark on an idle GPU.

```bash
python tests/efficiency/benchmark_forward.py \
  --data-root datasets/DanceTrack --split test \
  --frames-per-sequence 100 --warmup 30 --short-side 800 --max-long 1536 \
  --output outputs/speed
```

SYD-MOTR has **54.2M parameters**. The reference hardware was an Intel Core i7-13700K and one NVIDIA RTX 4090. The benchmark uses FP32, batch size 1, 16 CPU threads, matrix TF32 disabled and cuDNN TF32 enabled. It decodes with OpenCV, converts to RGB, resizes to 800 / 1536, applies ImageNet normalization and pads to stride 32 before timing.

The first 100 frames from each of 35 test videos yield 3,500 frames. Track state resets at each video boundary. Only the first 30 frames of the entire run are warmup, leaving 3,470 timed frames. The script synchronizes CUDA before and after each model call. Timing includes association and memory updates and excludes decoding, preprocessing, input transfer, and result export. FPS is the number of measured frames divided by the sum of their forward times.

The script writes per-frame timings to `timings.csv` and aggregate FPS to `summary.json`. The paper reports **38.6 FPS**, or 25.93 ms per measured frame.

For a full-split timing run, pass `--frames-per-sequence 0` and choose another output directory. This changes the workload.

## Tracking and attention demo

The [demo](../assets/demo.mp4) shows frames 11–48 of [DanceTrack](https://github.com/DanceTrack/DanceTrack) validation sequence `dancetrack0035` in slow motion. Both models process the video from frame 1. The two columns use the same crop and frame timing.

- **Tracking.** Yellow and blue boxes show the exported predictions for IDs 7 and 5. The target is the dancer labeled 4 in the dataset. The number and plot above each column show the intersection over union (IoU) between the ID 7 prediction and the target's ground-truth box. The reference target stays fixed throughout the clip.
- **Attention.** The lower panels follow the same ID 7 query in each model, even after an identity switch. We project its layer 4 image cross-attention weights onto the feature grids using the recorded sampling locations, average over eight heads, and sum the three upsampled maps. We smooth each map with a 21 × 21 Gaussian kernel and normalize each crop independently to [0, 1]. Compare the locations of the peaks across panels. Color intensity is relative to each crop. The dashed box shows the target's ground truth.
- **Comparison.** The left model uses joint self-attention in place of RDSA. The right model uses SYD-MOTR. This validation ablation uses up to seven observations in both models. The [released DanceTrack configuration](../configs/dancetrack.yaml) uses Pair reuse for up to 14 track observations. The benchmark table reports test-set results with that configuration.

At frame 27, ID 7 follows the neighboring dancer on the left and the original dancer on the right. The corresponding IoUs round to 0.00 and 0.98.

## Code guide

| Component | Source |
|:--|:--|
| Model and checkpoint loading | [SYD-MOTR](../module/syd_motr.py) |
| UQG | [Query generator](../module/nn/query_generator/generator.py) · [Track branch](../module/nn/query_generator/standard.py) · [Detection branch](../module/nn/query_generator/hybrid.py) |
| RDSA | [Attention](../module/nn/common/dual_branch_attention.py) · [Decoder](../module/nn/decoder/rtdetrv2_decoder.py) |
| LAM and track updates | [Memory](../module/nn/memory_token_extractor.py) · [Lifecycle](../module/nn/life_cycle_management.py) |
| Inference and scoring | [Inference](../script/inference.py) · [TrackEval wrapper](../script/evaluator.py) |
