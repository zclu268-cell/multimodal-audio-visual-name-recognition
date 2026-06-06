import os
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# ======================================================
# 路径配置（和 audio 风格一致）
# ======================================================
MODEL_PATH = "./models/visual_cnn_model.h5"
CLASSES_PATH = MODEL_PATH + ".classes.npy"
VISUAL_FEATURE_PATH = "./data/visual_features"


# 缓存
_visual_model = None
_visual_label_encoder = None


# ======================================================
# 加载视觉模型
# ======================================================
def load_visual_model():
    global _visual_model, _visual_label_encoder

    if _visual_model is None:
        print("[Visual] Loading visual CNN model...")
        _visual_model = load_model(MODEL_PATH)

        # 加载类别名称
        if os.path.exists(CLASSES_PATH):
            classes = np.load(CLASSES_PATH, allow_pickle=True)
        else:
            raise FileNotFoundError("[ERROR] Classes file missing.")

        _visual_label_encoder = LabelEncoder()
        _visual_label_encoder.fit(classes)

        print("[Visual] Loaded. Total classes =", len(_visual_label_encoder.classes_))

    return _visual_model, _visual_label_encoder


# ======================================================
# ROI → Block DCT → 64×64 reshape → CNN softmax
# ======================================================
def predict_visual_proba(roi_dct_vector_4096):
    """
    输入：4096 维 block-DCT 特征向量（来自 AV_004）
    输出：softmax 概率（20维）
    """
    model, encoder = load_visual_model()

    # reshape → (1, 64,64,1)
    x = roi_dct_vector_4096.reshape(1, 64, 64, 1)

    proba = model.predict(x, verbose=0)[0]
    return proba


# ======================================================
# Top-k 输出接口（与 audio 版保持一致）
# ======================================================
def predict_visual_topk(roi_dct_vector_4096, k=3):
    proba = predict_visual_proba(roi_dct_vector_4096)
    model, encoder = load_visual_model()

    top_idx = np.argsort(proba)[::-1][:k]
    top_labels = encoder.classes_[top_idx]
    top_probs = proba[top_idx]

    topk = [(name, float(prob)) for name, prob in zip(top_labels, top_probs)]
    return topk[0][0], topk
