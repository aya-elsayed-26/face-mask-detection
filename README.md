# face-mask-detection

This project is part of NTI training program.

## What's in `face_mask_detection.ipynb`

Two models are built and compared on the same data:

- **Model 1 (Baseline MLP)** — the Flatten + Dense architecture from the original class assignment (`MLP.ipynb`), adapted from cats/dogs to with_mask/without_mask. Images are loaded with OpenCV and split manually, exactly like the original assignment.
- **Model 2 (Improved CNN)** — a MobileNetV2 transfer-learning model, since a plain MLP on raw flattened pixels is a weak fit for image data.

Both are trained on `dataset/data` (80% train / 20% validation) and evaluated on `dataset/eval` — a labeled set of images neither model ever trains or validates on, so the reported test accuracy is a fair, unbiased comparison.

Whichever model scores higher test accuracy is saved as `face_mask_detector.keras` (+ `face_mask_labels.json`), which is what `streamlit_app.py` loads for the live camera demo.

## Running the app

```
streamlit run streamlit_app.py
```
