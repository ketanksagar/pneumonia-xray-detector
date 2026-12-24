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
Not yet filled in. Run evaluation, then `python -m src.update_readme`.

| Sensitivity | Specificity | ROC AUC |
|---|---|---|
| - | - | - |

## Limitations
- The images come from young children at a single medical center, so results may not
  carry over to adults, other hospitals or other scanners.
- Patient IDs are inferred from filenames and may be imperfect.
- A validation threshold may not hit the same sensitivity on test data.
- Grad-CAM is a rough sanity check, not proof the model reasons correctly.

## License
MIT (code only; the dataset has its own terms).
