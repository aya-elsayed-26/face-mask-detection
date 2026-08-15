# face-mask-detection

This project is part of NTI training program.

## What's in `face_mask_detection.ipynb`

**A trained model of the following specs:**

- **Baseline MLP** — the Flatten + Dense architecture from the original class assignment (`MLP.ipynb`), adapted from cats/dogs to with_mask/without_mask. Images are loaded with OpenCV and split manually, exactly like the original assignment.


The model is trained on `dataset/data` (80% train / 20% validation) and evaluated on `dataset/eval` — a labeled set of images the model never trains or validates on, so the reported test accuracy is a fair, unbiased comparison.

The `streamlit_app.py` loads the `face_mask_detector.keras` for the live camera demo.

## Running the app

```
streamlit run streamlit_app.py
```
