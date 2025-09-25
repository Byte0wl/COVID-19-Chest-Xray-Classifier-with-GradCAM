import os
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models

from gradcam import GradCAM

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_module_by_name(root: nn.Module, name: str) -> nn.Module:
    # name like "layer3" or "features.denseblock3"
    if not name:
        return root
    mod = root
    for attr in name.split("."):
        if attr.isdigit():
            mod = mod[int(attr)]
        else:
            mod = getattr(mod, attr)
    return mod

def last_conv_in(module: nn.Module) -> nn.Module:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d found")
    return last

@st.cache_resource
def load_model(weights_path: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(weights_path, map_location=device)
    model_name = ckpt['model_name']
    class_names = ckpt['class_names']

    if model_name == 'resnet50':
        model = models.resnet50()
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(class_names))
        layer_options = {
            "layer2 (sharper)": "layer2",
            "layer3 (medium)": "layer3",
            "layer4 (coarser, default)": "layer4",
        }
        default_key = "layer4 (coarser, default)"
    else:  # densenet121
        model = models.densenet121()
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, len(class_names))
        layer_options = {
            "features.denseblock3 (sharper)": "features.denseblock3",
            "features.denseblock4 (coarser, default)": "features.denseblock4",
        }
        default_key = "features.denseblock4 (coarser, default)"

    model.load_state_dict(ckpt['model_state'])
    model.eval().to(device)
    return model, layer_options, default_key, class_names, device

def preprocess(img: Image.Image):
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tf(img).unsqueeze(0)

def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha: float = 0.35):
    import matplotlib.cm as cm
    cam_rgb = cm.jet(cam)[..., :3]
    cam_img = (cam_rgb * 255).astype(np.uint8)

    base = img.resize((cam.shape[1], cam.shape[0]))
    base = np.array(base).astype(np.float32)
    if base.ndim == 2:
        base = np.stack([base, base, base], axis=-1)

    overlay = (1 - alpha) * base + alpha * cam_img
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)

# ---------------- UI ----------------
st.set_page_config(page_title="CXR Classifier (Grad-CAM)", layout="centered")
st.title("Chest X-ray Classifier (Grad-CAM)")

weights_path = st.text_input("Path to weights (.pt)", value="weights/best.pt")

model = None
if weights_path and os.path.exists(weights_path):
    try:
        # ✅ correct unpacking
        model, layer_options, default_key, class_names, device = load_model(weights_path)
        st.success(f"Loaded model: {weights_path}")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        model = None
else:
    st.info("Train a model first, then provide the weights path.")

uploaded = st.file_uploader("Upload chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])

if model and uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded", use_container_width=True)

    x = preprocess(img).to(device)

    # forward pass (no_grad for probs display)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    st.subheader("Predicted probabilities")
    for cls, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
        st.write(f"**{cls}**: {p*100:.1f}%")
        st.progress(float(p))

    # ▼ choose Grad-CAM layer (earlier = sharper)
    cam_layer_key = st.selectbox(
        "Grad-CAM layer (earlier = sharper)",
        list(layer_options.keys()),
        index=list(layer_options.keys()).index(default_key),
    )
    cam_layer_name = layer_options[cam_layer_key]
    target_module = get_module_by_name(model, cam_layer_name)
    target_layer = last_conv_in(target_module)

    # Grad-CAM for the top class (ensure we run with grad)
    top_idx = int(np.argmax(probs))
    cam_engine = GradCAM(model, target_layer)
    logits = model(x)  # forward WITH grad
    
    cam = cam_engine(logits, class_idx=top_idx)[0, 0].cpu().numpy()

    heat = overlay_heatmap(img, cam, alpha=0.35)
    st.subheader(f"Grad-CAM: focus for '{class_names[top_idx]}'")
    st.image(heat, use_container_width=True)

    st.caption("Tip: Earlier layers give finer maps; layer4/denseblock4 are coarser.")
