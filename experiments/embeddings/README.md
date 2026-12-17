# Post-hoc transformations of pretrained embeddings

| Script | What | Output |
|---|---|---|
| `extract_embeddings.py` | extracts CLIP, DINOv2, ViT embeddings with class labels | `embeddings_out/embeddings_<model>.npz` |
| `posthoc_transformations.py` | previous version of Fig. 2 (fitted on all images) and the correlation matrices of Fig. S9: dependence and structure of the original coordinates, the Procrustes rotation, $T_\lambda$ and $T_{ex}$, for the 20 animal classes | `results/embeddings/posthoc_transformations.csv` |
| `heldout_eval.py` | the same metrics out of sample: 5-fold stratified CV (80% fit, 20% held out), everything fitted on the fit part and applied to the held-out part: Fig. 2 (20 classes) and Fig. S8 (40 classes) | `results/embeddings/heldout_metrics_40classes.csv`, `heldout_metrics_20classes.csv` |
| `generate_and_classify.py` | generates latent observations of two classes in each $T_\lambda$ space and classifies them with one-vs-rest classifiers trained on the real images (Fig. 3: one fixed classifier, generated vectors mapped back with $T_\lambda^{-1}$, 20 animal classes, 20 generations) | `results/embeddings/contingency_tables.csv` |

`utils.py` holds the helper functions (Hungarian matching, Kabsch rotation, $T_\lambda$) used by
`posthoc_transformations.py`.

## Data

Tiny-ImageNet (`zh-plus/tiny-imagenet` on Hugging Face), 2,000 images from 40 classes.
Install `transformers torch torchvision pillow nltk datasets` and run

```bash
python extract_embeddings.py --hf-dataset zh-plus/tiny-imagenet --out-dir embeddings_out
```

(see the docstring of `extract_embeddings.py` for all options). It also downloads the BREEDS
class hierarchy into `breeds_info/`, whose `node_names.txt` gives the class names used in Fig. S9.

## Changes after review

- **Out-of-sample evaluation.** The previous Fig. 2, where all transformations were fitted and
  evaluated on the same images, was removed. As suggested by the reviewer, the new Fig. 2 shows
  the transformations estimated on the training part and applied to the held-out part
  (5-fold cross-validation). As in the previous Fig. 2, the main text uses the 20 animal
  classes. The supplement (Fig. S8) shows the same for all 40 classes, as in the rebuttal.
- **Classification of generated samples.** The classification experiment from the rebuttal
  was redone with the 20 animal classes and with 20 repeated generations (Fig. 3), to make the
  results more robust. The conclusion of the rebuttal holds.
- **All models.** Both experiments were repeated for all three models: CLIP, DINOv2 and ViT.
