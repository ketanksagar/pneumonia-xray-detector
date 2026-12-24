# Chest X-ray Pneumonia Detector

**Author:** Ketan Ksagar

A ResNet18 transfer-learning project that classifies chest X-rays as `NORMAL` or
`PNEUMONIA`, with Grad-CAM heatmaps and a Streamlit demo.

> **Educational use only.** This is not a medical device and must not be used for diagnosis.

## Features
- Patient-level train/validation split (based on filenames) to limit data leakage
- Class-weighted loss for the imbalanced data
- Decision threshold chosen on validation data (target sensitivity 95%)
- Test report: sensitivity, specificity, ROC AUC, confusion matrix
- Grad-CAM heatmaps in a web app

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
from Kaggle, check its license terms, and unzip it so you have:
```
data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/
```

## Train on Google Colab
Open `train_colab.ipynb` in Colab and follow the cells.

## Run
```bash
python -m src.train        # saves models/model.pt (use a GPU, e.g. Google Colab)
python -m src.evaluate     # writes outputs/
python -m src.update_readme  # fills in Results
streamlit run app.py
pytest
```

## Results
Measured on the dataset's test folder.

| Sensitivity | Specificity | ROC AUC | Accuracy |
|---|---|---|---|
| 96.9% | 83.8% | 0.971 | 92.0% |

On 624 test images, the model reached 92.0% accuracy and a ROC AUC of 0.971. For comparison,
labeling every image as pneumonia would score 62.5%.

- **Pneumonia cases:** 378 of 390 were caught and 12 were missed.
- **Normal cases:** 196 of 234 were correctly passed and 38 were false alarms.

The decision threshold (0.94) was chosen on validation data with a target of 95% sensitivity,
because missing pneumonia was treated as the more serious error. The model reached 96.9%
sensitivity on the test set. Specificity is lower, at 83.8%, so a meaningful share of healthy
images are still flagged.

These results come from a single training run on one dataset. They do not show how the model
would perform in a clinical setting.

![Confusion matrix](confusion_matrix.png)
![ROC curve](roc_curve.png)

## Error analysis
The model made 50 errors on the test set: 12 missed pneumonia cases and 38 false alarms.

**Missed cases**
- They were split evenly between bacterial (6) and viral (6) pneumonia, going by the filenames.
- 5 of the 12 scored 0.88 or higher, close to the 0.94 threshold.

**False alarms**
- The model was often confidently wrong: 24 of the 38 scored 0.99 or higher, so its scores
  should not be read as probabilities.
- 31 of the 38 filenames start with `NORMAL2`. I have not compared this with the share of
  `NORMAL2` files among all normal test images.

**Heatmaps**
In 11 of the 12 highest-scoring false alarms, and many of the missed cases, Grad-CAM was
strongest toward the lower right of the image, sometimes reaching outside the lungs. A few
missed cases lit up a top corner. This could mean the model relies partly on cues unrelated to
disease. It is not proven: I have not checked whether correct predictions show the same
pattern, and Grad-CAM is only a rough guide.

**Possible next steps:** compare heatmaps on correct predictions, crop to the lung area and
remove text markers, and check probability calibration. Any change should be tuned on
validation data, not on these test errors.

![Missed pneumonia cases](missed.png)
![Highest-scoring false alarms](false_alarms.png)

X-ray images: Kermany et al. (2018), [dataset](https://data.mendeley.com/datasets/rscbjbr9sj/2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized, with heatmaps and scores added.

## Limitations
- The images come from young children at a single medical center, so results may not
  carry over to adults, other hospitals or other scanners.
- Patient IDs are inferred from filenames and may be imperfect.
- A validation threshold may not hit the same sensitivity on test data.
- Grad-CAM is a rough sanity check, not proof the model reasons correctly.

## License
MIT (code only; the dataset has its own terms).
