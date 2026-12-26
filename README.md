# Smart Checkout: food detection for canteen self-checkout

**Live demo: [huggingface.co/spaces/AyoubX123X/smart-checkout](https://huggingface.co/spaces/AyoubX123X/smart-checkout)**

Photograph a tray, get an itemised bill. A YOLOv8s detector fine-tuned on 241 food classes finds every item on the tray, and a small checkout layer turns the detections into a priced receipt. Items the model is unsure about are flagged for a staff check instead of being charged blindly.

I built this as a portfolio project to show the full path from a large dataset to a working demo: training on a free GPU, diagnosing a weak first result, a controlled experiment that fixed it, honest evaluation on a held-out test split, and an application on top.

![Learning curves of the two experiments](docs/assets/learning_curves.png)

## Results

Evaluated on the held-out GFSD test split (3,486 images, 10,652 objects), which was never used for training or model selection.

| Model | Optimizer | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Experiment 1 | AdamW, lr0 0.01 | 0.542 | 0.491 | 0.519 | 0.443 |
| **Experiment 2 (final)** | **SGD, lr0 0.01** | **0.646** | **0.594** | **0.643** | **0.559** |
| Dataset authors, YOLOv8s ([published](https://huggingface.co/datasets/issai/Global_Gastronomic_Culinary_Dataset)) | not stated | | | 0.668 | 0.584 |

The final model is 0.025 below the published YOLOv8s result on both metrics. Inference takes about 7 ms per image on a Tesla T4.

![Test results compared](docs/assets/test_comparison.png)

## What went wrong first, and how I found it

The first run (AdamW, lr0 0.01) finished well below the published baseline: 0.519 mAP50 against 0.668. The curve gave the clue. After one epoch the model scored only 0.027 mAP50, although it started from COCO-pretrained weights that should transfer quickly.

When Ultralytics chooses AdamW by itself, its formula sets a far smaller learning rate for 241 classes: about 0.00004. A step size 250 times larger most likely overwrote the pretrained features at the start, and the model spent its 50 epochs relearning them.

To test this, I ran a second experiment that changed one thing only: the optimizer (SGD, for which lr0 0.01 is the standard setting). Data, image size, batch size, epochs and seed stayed the same.

| Validation mAP50 | Epoch 1 | Epoch 5 | Epoch 10 | Epoch 50 |
|---|---|---|---|---|
| Experiment 1 (AdamW) | 0.027 | 0.177 | 0.313 | 0.537 |
| Experiment 2 (SGD) | 0.169 | 0.354 | 0.494 | 0.661 |

Experiment 2 passed the best score of Experiment 1 by epoch 13, and gained 0.124 mAP50 on the test split. 223 of the 241 classes improved.

## Where the model still fails

![Per-class accuracy](docs/assets/per_class.png)

- **Vague classes, not small ones.** The number of test examples per class barely explains accuracy (correlation of 0.21 with log instance count). The weakest classes are umbrella labels whose members look very different: `sweets` (0.05 mAP50), `desserts` (0.20), `pastry` (0.30), `vegetable based cooked food` (0.33). For a real checkout these should be split into the specific products a canteen sells.
- **Similar-looking dishes.** Soups (`meat based soup` 0.15, `shorpa` 0.11), grilled meats (`ribs` 0.13, `boiled meat` 0.22) and sauces get confused with each other. A canteen knows its daily menu, so restricting predictions to the dishes on sale would remove many of these errors.
- **Strong classes** are visually distinct dishes: `plov` 0.97, `broccoli` 0.94, `pizza` 0.91, `bacon` 0.94.

Full per-class numbers: [results/exp2_sgd_test_per_class.csv](results/exp2_sgd_test_per_class.csv).

## The checkout app

```
app/
  app.py            Gradio interface: upload a tray photo, see boxes and the bill
  checkout.py       groups detections into receipt lines, flags uncertain items
  menu_prices.csv   one demo price (EUR) for each of the 241 classes
tests/              unit tests for the checkout logic
```

Design choices that matter for a real self-checkout:

- **Uncertain items are flagged, not charged silently.** Any item detected below the review threshold (default 0.5) is marked for a staff check.
- **Unknown items are never charged.** A class missing from the menu is listed separately.
- **The receipt logic is independent of the model**, so it is tested without a GPU and the detector can be swapped.
- **Billing is per portion by default.** Each item is billed once per tray, however many pieces the model finds: five cherry tomatoes on a plate are one side of tomatoes, not five. The bill still shows the pieces seen. A *Per piece* switch bills every detection, for items sold by the piece such as bottles or bread rolls. Limit: two real portions of the same dish on one tray are billed once, so a cashier, or the per piece mode, has to catch that case. On the three demo plates the per portion totals are EUR 24.40, 5.70 and 12.70 (per piece: 33.90, 15.20, 27.30).

Run it locally:

```bash
pip install -r requirements.txt
python app/app.py   # downloads the trained weights from the v1.0 release on first run
pytest -q
```

## Training setup

- Model: YOLOv8s (11.2M parameters), COCO-pretrained, Ultralytics 8.4.233
- Data: GFSD (Global Gastronomic Culinary Dataset), 241 classes, 27,303 train / 3,356 validation / 3,486 test images
- 640 px, batch 8, 50 epochs, seed 0, default Ultralytics augmentation
- Hardware: one Tesla T4 on Google Colab free tier, about 11 minutes per epoch

Free Colab sessions stop after a few hours, so the training notebook saves a checkpoint to Google Drive after every epoch, alternating between two files so an interrupted upload can never corrupt the only copy, and resumes automatically from the newest valid one. Each experiment took about five sessions.

Reproduce: `python scripts/train.py --data path/to/ggcd.yaml --optimizer SGD`, or run [notebooks/train_exp2_sgd.ipynb](notebooks/train_exp2_sgd.ipynb) on Colab.

## Limitations

- The training images are mostly Central Asian and international food scenes, so accuracy on another region's dishes will be lower.
- Prices are invented demo values.
- One model size and one seed were tested. Larger models score higher in the dataset paper; I chose YOLOv8s for speed on modest hardware.

## Data and licences

- Dataset: GFSD, the [Global Gastronomic Culinary Dataset](https://huggingface.co/datasets/issai/Global_Gastronomic_Culinary_Dataset), from the Institute of Smart Systems and Artificial Intelligence (ISSAI), Nazarbayev University. Licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The images are not included in this repository.
- Demo example photos: The three example plates in the demo come from the GFSD test split, so the model never saw them during training. They are originally from [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) (Thames et al., CVPR 2021, Google Research): plates photographed in Google cafeterias, which Google releases "under the Creative Commons V4.0 license" (listed as CC BY 4.0 on dataset mirrors).
  - Karabay, A., Varol, H. A., and Chan, M. Y. (2025). Improved food image recognition by leveraging deep learning and data-driven methods with an application to Central Asian Food Scene. *Scientific Reports*, 15, 14043.
  - Thames, Q., et al. (2021). Nutrition5k: Towards automatic nutritional understanding of generic food. *CVPR*. GFSD combines the Central Asian Food Scenes Dataset with annotated Nutrition5k images.
- Because of the dataset licence, the trained weights are for non-commercial use only.
- Code: AGPL-3.0, as required by Ultralytics.

## Author

Ayoub Ben-Yamina, M.Sc. Artificial Intelligence. [GitHub](https://github.com/AyoubCreates)
