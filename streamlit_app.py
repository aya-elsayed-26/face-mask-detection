import time
import json
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
import os
from pathlib import Path


@st.cache_resource
def load_labels(path):
    with open(path, 'r') as f:
        return json.load(f)


@st.cache_resource
def load_mask_model(path):
    model = load_model(path)
    return model


def preprocess_face(face_img, target_size):
    # `target_size` comes from model.input_shape[1:3] -> (height, width).
    # cv2.resize expects (width, height).
    resize_target = (int(target_size[1]), int(target_size[0]))
    face = cv2.resize(face_img, resize_target)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype('float32')
    # NOTE: no MobileNetV2 preprocess_input here — the trained model already
    # applies it internally as its first layers, so the input here must stay
    # raw pixels in [0, 255]. Preprocessing again would double-normalize and
    # collapse the input to near-constant values.
    face = np.expand_dims(face, axis=0)
    return face


def main():
    st.title('Face Mask Detection — Live Camera')

    model_path = st.sidebar.text_input('Model path', 'face_mask_detector.keras')
    labels_path = st.sidebar.text_input('Labels JSON', 'face_mask_labels.json')

    try:
        labels = load_labels(labels_path)
    except Exception as e:
        st.error(f'Failed to load labels: {e}')
        return

    # Normalize labels: support both list (saved class_names) and dict formats
    if isinstance(labels, dict):
        labels_map = {str(k): v for k, v in labels.items()}
    elif isinstance(labels, list):
        labels_map = {str(i): name for i, name in enumerate(labels)}
    else:
        labels_map = {}

    # If saved labels look incorrect (e.g., ['data','eval']), try to auto-detect
    # class folders under the local dataset directory (common layout: dataset/data/with_mask).
    if not any(('mask' in v.lower() or 'with' in v.lower() or 'without' in v.lower()) for v in labels_map.values()):
        possible_paths = [Path('dataset') / 'data', Path('dataset')]
        for p in possible_paths:
            if p.exists() and p.is_dir():
                subdirs = sorted([d.name for d in p.iterdir() if d.is_dir()])
                # Expect subdirs like 'with_mask' and 'without_mask'
                if any('with' in s.lower() for s in subdirs) and any('without' in s.lower() for s in subdirs):
                    labels_map = {str(i): name for i, name in enumerate(subdirs)}
                    st.sidebar.info(f'Auto-detected labels from {p}: {subdirs}')
                    break

    try:
        model = load_mask_model(model_path)
    except Exception as e:
        st.error(f'Failed to load model: {e}')
        return

    input_shape = tuple(model.input_shape[1:3])

    st.sidebar.write('Model input shape: {}'.format(input_shape))

    run = st.sidebar.button('Start camera')
    stop = st.sidebar.button('Stop camera')

    if 'running' not in st.session_state:
        st.session_state.running = False

    if run:
        st.session_state.running = True
    if stop:
        st.session_state.running = False

    FRAME_WINDOW = st.image([])

    # Haar cascade for face detection
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cap = None
    try:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except Exception:
        st.error('Could not open camera.')
        return

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            st.warning('Failed to read frame from camera.')
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            try:
                face_input = preprocess_face(face_img, input_shape)
                preds = model.predict(face_input)
                if preds.shape[-1] == 1:
                    prob = float(preds[0][0])
                    # assume single-output: probability of 'with_mask'
                    label_idx = 1 if prob > 0.5 else 0
                    confidence = prob if prob > 0.5 else 1 - prob
                else:
                    label_idx = int(np.argmax(preds))
                    confidence = float(np.max(preds))

                raw_label = labels_map.get(str(label_idx), str(label_idx))
                # Map raw labels to standardized display labels: 'mask' or 'no-mask'.
                # Check 'without' first: 'without_mask' also contains the substring
                # 'mask', so a naive "'mask' in raw_label" check matches both classes.
                if 'without' in raw_label.lower():
                    display_label = 'no-mask'
                    color = (0, 0, 255)
                else:
                    display_label = 'mask'
                    color = (0, 255, 0)
            except Exception:
                display_label = 'error'
                confidence = 0.0
                color = (255, 255, 0)

            text = f"{display_label}: {confidence*100:.1f}%"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        time.sleep(0.03)

    if cap is not None:
        cap.release()

    st.sidebar.info('Camera stopped.')


if __name__ == '__main__':
    main()
