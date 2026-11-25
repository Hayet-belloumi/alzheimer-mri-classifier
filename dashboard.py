"""Streamlit dashboard: Alzheimer MRI stage classification with Grad-CAM.

Inference-only: reads a trained model and precomputed metrics from artifacts/.
Training lives in train.py, evaluation in evaluate.py.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
st.set_page_config(page_title="Alzheimer MRI Classifier", page_icon="🧠", layout="wide")

CLASS_NAMES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
CLASS_COLORS = {"NonDemented": "#2ecc71", "VeryMildDemented": "#f1c40f",
                "MildDemented": "#e67e22", "ModerateDemented": "#e74c3c"}
ART = "artifacts"
NEW_MODEL, LEGACY_MODEL = os.path.join(ART, "model.keras"), "best_model_improved.h5"


def read_json(path):
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return None


@st.cache_resource
def load_model():
    """Prefer the new pipeline model; fall back to the legacy .h5 (expects [0,1] input)."""
    if os.path.exists(NEW_MODEL):
        return tf.keras.models.load_model(NEW_MODEL), "in_model", "MobileNetV2 (v2 pipeline)"
    return tf.keras.models.load_model(LEGACY_MODEL, compile=False), "rescale", "MobileNetV2 (legacy)"


def preprocess(img, mode):
    arr = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32)
    if mode == "rescale":
        arr = arr / 255.0
    return arr[None]


def is_backbone(layer):
    return isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower()


def predict_with_gradcam(model, x):
    """Run the model layer by layer, keep the backbone's last feature map, compute Grad-CAM."""
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        h, feats = x, None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            h = layer(h, training=False)
            if is_backbone(layer):
                feats = h
                tape.watch(feats)
        probs = h
        top = tf.argmax(probs[0])
        score = probs[:, top]
    if feats is None:
        return probs.numpy()[0], None
    grads = tape.gradient(score, feats)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(feats[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    return probs.numpy()[0], cam


def overlay(img, cam, alpha=0.45):
    base = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    heat = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((224, 224), Image.BICUBIC)) / 255.0
    # Jet colormap: blue (low) -> cyan -> yellow -> red (high)
    color = np.stack([np.clip(1.5 - np.abs(4 * heat - 3), 0, 1),
                      np.clip(1.5 - np.abs(4 * heat - 2), 0, 1),
                      np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)], axis=-1)
    brain = (base.mean(-1, keepdims=True) > 0.05)  # color only the brain, keep background black
    out = np.where(brain, (1 - alpha) * base + alpha * color, base)
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


model, prep_mode, model_name = load_model()
metrics = read_json(os.path.join(ART, "metrics.json")) or read_json(os.path.join(ART, "metrics_legacy.json"))
history = read_json(os.path.join(ART, "history.json"))

st.title("🧠 Alzheimer's Disease MRI Stage Classification")
st.caption(f"Model: {model_name} · 4 classes · Grad-CAM explainability · research use only")

tab_pred, tab_perf, tab_about = st.tabs(["🔍 Predict", "📈 Performance", "ℹ️ About"])

with tab_pred:
    uploaded = st.file_uploader("Upload a brain MRI slice (axial, JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded)
        t0 = time.time()
        probs, cam = predict_with_gradcam(model, preprocess(img, prep_mode))
        dt = time.time() - t0
        pred = CLASS_NAMES[int(probs.argmax())]

        c1, c2, c3 = st.columns(3)
        c1.image(img.convert("RGB"), caption="Input MRI", use_container_width=True)
        if cam is not None:
            c2.image(overlay(img, cam), caption="Grad-CAM: regions driving the prediction",
                     use_container_width=True)
        with c3:
            st.subheader(pred)
            st.metric("Confidence", f"{probs.max():.1%}")
            st.caption(f"Inference: {dt:.2f}s")
            fig = px.bar(pd.DataFrame({"Class": CLASS_NAMES, "Probability": probs}),
                         x="Probability", y="Class", orientation="h", color="Class",
                         color_discrete_map=CLASS_COLORS, range_x=[0, 1])
            fig.update_layout(showlegend=False, height=260, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)
        st.info("Not a diagnostic tool. Predictions must be reviewed by a qualified clinician.")

with tab_perf:
    if not metrics:
        st.warning("No metrics found. Run `python evaluate.py` to generate artifacts/metrics.json.")
    else:
        if metrics.get("leaky"):
            st.error("These scores come from the legacy random split, where most validation images have "
                     "a near-duplicate in the training set. They overestimate real performance. "
                     "Retrain with split.py + train.py and run evaluate.py for honest numbers.")
        st.caption(f"Test set: {metrics['test_source']} · {metrics['n_test']:,} images")
        k = st.columns(4)
        k[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
        k[1].metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}")
        k[2].metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        k[3].metric("ROC-AUC (OvR)", f"{metrics['roc_auc_ovr']:.3f}" if metrics.get("roc_auc_ovr") else "n/a")

        c1, c2 = st.columns(2)
        with c1:
            cm = np.array(metrics["confusion_matrix"])
            cm_norm = cm / cm.sum(1, keepdims=True)
            fig = px.imshow(cm_norm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=".1%",
                            color_continuous_scale="Blues", labels=dict(x="Predicted", y="True"),
                            title="Confusion matrix (row-normalized)")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            rep = metrics["report"]
            df = pd.DataFrame({m: [rep[c][m] for c in CLASS_NAMES] for m in ["precision", "recall", "f1-score"]},
                              index=CLASS_NAMES)
            fig = go.Figure([go.Bar(name=m, x=CLASS_NAMES, y=df[m]) for m in df.columns])
            fig.update_layout(barmode="group", title="Per-class metrics", yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)

        if history:
            c1, c2 = st.columns(2)
            for col, key, title in [(c1, "accuracy", "Accuracy"), (c2, "loss", "Loss")]:
                fig = go.Figure([go.Scatter(y=history[key], name="train"),
                                 go.Scatter(y=history[f"val_{key}"], name="validation")])
                if "phase2_start_epoch" in history:
                    fig.add_vline(x=history["phase2_start_epoch"] - 0.5, line_dash="dot",
                                  annotation_text="fine-tuning")
                fig.update_layout(title=f"{title} per epoch", xaxis_title="Epoch")
                col.plotly_chart(fig, use_container_width=True)

with tab_about:
    st.markdown("""
**Task.** Classify an axial brain MRI slice into four stages: NonDemented, VeryMildDemented,
MildDemented, ModerateDemented.

**Data.** 40,000 JPG slices (10,000 per class), produced by augmenting a much smaller set of
original scans.

**Key finding: data leakage.** With a random split, ~93% of validation images have a near-identical
copy in the training set, which explains the ~99% legacy accuracy. `split.py` groups near-duplicates
with a flip-invariant perceptual hash and splits by group. The most reliable test is a set of
original, never-augmented scans (`evaluate.py --test-dir`).

**Model.** MobileNetV2 (ImageNet) with two-phase transfer learning: frozen backbone + head,
then fine-tuning of the top 40 layers at a low learning rate. Class weights, label smoothing,
mild anatomy-preserving augmentation.

**Explainability.** Grad-CAM on the last convolutional feature map.

**Disclaimer.** Research and education only. Not a medical device.
""")
