import os
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# ============================================================
# 1. Load visual features (集中存储)
# ============================================================
visual_feature_path = "./data/visual_features/X_visual_fullDCT.npy"
visual_labels_path  = "./data/visual_features/y_visual_labels.npy"
visual_video_path   = "./data/visual_features/visual_video_paths.npy"

X_visual = np.load(visual_feature_path)           # (N, 4096)
y_visual = np.load(visual_labels_path)            # (N,)
visual_paths = np.load(visual_video_path)         # (N,)

print("Loaded VISUAL:", X_visual.shape, y_visual.shape)

# Convert visual_paths (dtype=bytes?) to string
visual_paths = np.array([p.decode() if isinstance(p, bytes) else p for p in visual_paths])


# ============================================================
# 2. Load audio features (分文件存储)
# ============================================================
audio_root = "./data/processed_audio_feature_advanced/"
audio_features = []
audio_labels = []
audio_paths = []
audio_features = []
audio_labels = []
audio_paths = []

def load_audio_file(full_path):
    obj = np.load(full_path, allow_pickle=True)

    if isinstance(obj, np.ndarray) and obj.dtype == object:
        try:
            obj = obj.item()
        except:
            pass

    # Advanced MFCC dict
    if isinstance(obj, dict):
        mfcc = obj["mfcc"]  # shape = (T, 40)
        mfcc_mean = mfcc.mean(axis=0)  # → fixed 40-d vector
        label = obj["label"]
        path = obj["path"]
        return mfcc_mean, label, path

    # Baseline audio: raw ndarray (T, 40)
    elif isinstance(obj, np.ndarray):
        mfcc = obj
        mfcc_mean = mfcc.mean(axis=0)
        return mfcc_mean, None, full_path

    else:
        raise ValueError(full_path)


# ============================================================
# Load all audio files
# ============================================================
for speaker in os.listdir(audio_root):
    speaker_dir = os.path.join(audio_root, speaker)
    if not os.path.isdir(speaker_dir):
        continue

    for file in os.listdir(speaker_dir):
        if file.endswith(".npy"):
            full_path = os.path.join(speaker_dir, file)

            mfcc, label, path = load_audio_file(full_path)

            audio_features.append(mfcc)
            audio_labels.append(label)
            audio_paths.append(path)

print("Loaded AUDIO:", len(audio_features), len(audio_labels))


# ============================================================
# 3. 对齐 audio & visual（按 filename without extension）
# ============================================================
def extract_basename(path):
    name = os.path.basename(path)
    name = os.path.splitext(name)[0]
    return name.lower()

visual_keys = np.array([extract_basename(p) for p in visual_paths])
audio_keys  = np.array([extract_basename(p) for p in audio_paths])

fusion_visual = []
fusion_audio  = []
fusion_labels = []

for i, v_key in enumerate(visual_keys):
    matches = np.where(audio_keys == v_key)[0]
    if len(matches) == 1:
        j = matches[0]
        fusion_visual.append(X_visual[i])
        fusion_audio.append(audio_features[j])
        fusion_labels.append(y_visual[i])

fusion_visual = np.array(fusion_visual)
fusion_audio  = np.array(fusion_audio)
fusion_labels = np.array(fusion_labels)

print("Aligned samples:", fusion_visual.shape, fusion_audio.shape)


# ============================================================
# 4. Early Fusion = concat visual + audio
# ============================================================
X_early = np.concatenate([fusion_visual, fusion_audio], axis=1)
y_early = np.array(fusion_labels)

print("EARLY FUSION:", X_early.shape)   # (N, 4096 + 40 = 4136)


# ============================================================
# 5. Split Train / Val / Test
# ============================================================
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X_early, y_early, test_size=0.30, random_state=42, stratify=y_early
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=1/3, random_state=42, stratify=y_tmp
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


# ============================================================
# 6. Model (simple MLP classifier for fair comparison)
# ============================================================
model = MLPClassifier(hidden_layer_sizes=(256,128), max_iter=500)

print("\nTraining Early Fusion MLP...\n")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print("\nEarly Fusion Test Accuracy =", test_acc)


# ============================================================
# 7. Confusion Matrix
# ============================================================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(11, 8))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Early Fusion Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig("./figure/early_fusion_confusion_matrix.png")
plt.show()


# ============================================================
# 8. Save model
# ============================================================
joblib.dump(model, "./models/early_fusion_MLP.pkl")
print("Model saved.")



#####
# ============================================================
#  Plot Early Fusion Accuracy (Train / Val / Test)
# ============================================================
train_acc = accuracy_score(y_train, model.predict(X_train))
val_acc   = accuracy_score(y_val, model.predict(X_val))
test_acc  = accuracy_score(y_test, y_pred)

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(["Train","Val","Test"], [train_acc, val_acc, test_acc], marker="o")
plt.ylim(0,1)
plt.title("Early Fusion Accuracy")
plt.ylabel("Accuracy")

# ============================================================
#  Plot Early Fusion Loss Curve (pseudo-loss for MLP)
# ============================================================
# MLP 没有真实每 epoch loss，所以我们用 "negative log-likelihood proxy"
from sklearn.metrics import log_loss

loss_train = log_loss(y_train, model.predict_proba(X_train))
loss_val   = log_loss(y_val, model.predict_proba(X_val))
loss_test  = log_loss(y_test, model.predict_proba(X_test))

plt.subplot(1,2,2)
plt.plot([0,1,2], [loss_train, loss_val, loss_test], marker="o")
plt.xticks([0,1,2], ["Train","Val","Test"])
plt.title("Early Fusion Loss")
plt.ylabel("Loss")

plt.tight_layout()
plt.savefig("./figure/early_fusion_acc_loss.png", dpi=300)
plt.show()

