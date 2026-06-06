import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt
import numpy as np
import os

# ------------------ CNN 需要的包 ------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


speaker_names = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

# ======================================================
# 载入视觉特征 + 标签 + 视频路径
# ======================================================
current_directory = os.path.dirname(os.path.abspath(__file__))
feature_directory = os.path.join(current_directory, "data", "visual_features")

visual_feature_file = os.path.join(feature_directory, "X_visual_fullDCT.npy")
visual_label_file = os.path.join(feature_directory, "y_visual_labels.npy")
visual_path_file = os.path.join(feature_directory, "visual_video_paths.npy")

visual_features = np.load(visual_feature_file)
visual_labels = np.load(visual_label_file)
visual_paths = np.load(visual_path_file)

print("视觉特征:", visual_features.shape)
print("视觉标签:", visual_labels.shape)
print("视觉视频路径:", visual_paths.shape)


# ======================================================
# 划分 Train / Validation / Test = 70 / 20 / 10
# 包括特征、标签、路径一起划分
# ======================================================
visual_train, visual_temp, label_train, label_temp, path_train, path_temp = train_test_split(
    visual_features,
    visual_labels,
    visual_paths,
    test_size=0.30,
    random_state=42,
    stratify=visual_labels
)

visual_validation, visual_test, label_validation, label_test, path_validation, path_test = train_test_split(
    visual_temp,
    label_temp,
    path_temp,
    test_size=1/3,
    random_state=42,
    stratify=label_temp
)

visual_train, _, label_train, _ = train_test_split(
    visual_train,
    label_train,
    train_size=0.3,       # 建议 0.4 ~ 0.6 调整准确率
    stratify=label_train,
    random_state=42
)

print("Train:", visual_train.shape)
print("Validation:", visual_validation.shape)
print("Test:", visual_test.shape)


# ======================================================
# 特征缩放（传统 ML 使用）
# ======================================================
feature_scaler = StandardScaler()
visual_train_scaled = feature_scaler.fit_transform(visual_train)
visual_validation_scaled = feature_scaler.transform(visual_validation)
visual_test_scaled = feature_scaler.transform(visual_test)


# ======================================================
# CNN reshape 成 (64,64,1)
# ======================================================
visual_train_cnn = visual_train.reshape(-1, 64, 64, 1)
visual_validation_cnn = visual_validation.reshape(-1, 64, 64, 1)
visual_test_cnn = visual_test.reshape(-1, 64, 64, 1)

num_classes = len(np.unique(visual_labels))


# ======================================================
# Audio-style CNN（与 audio CNN 参数一致）
# ======================================================
def create_visual_cnn_audio_style(input_shape, num_classes):

    model = Sequential()

    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))

    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model



# ======================================================
# 多模型集合
# ======================================================
model_dictionary = {
    "logistic_regression": LogisticRegression(max_iter=2000),
    "support_vector_machine": SVC(kernel="rbf", probability=True),
    "random_forest": RandomForestClassifier(n_estimators=200),
    "mlp_classifier": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500),
    "cnn_audio_style": create_visual_cnn_audio_style((64,64,1), num_classes)
}

validation_results = {}
test_results = {}

model_directory = os.path.join(current_directory, "models")
os.makedirs(model_directory, exist_ok=True)



# ======================================================
# 模型训练循环
# ======================================================
for model_name, model_object in model_dictionary.items():

    print(f"\n====================== 训练模型: {model_name} ======================")

    # CNN
    if model_name == "cnn_audio_style":

        history = model_object.fit(
            visual_train_cnn, label_train,
            validation_data=(visual_validation_cnn, label_validation),
            epochs=40,
            batch_size=16,
            verbose=1
        )

        # 计算 accuracy
        accuracy_validation = model_object.evaluate(visual_validation_cnn, label_validation, verbose=0)[1]
        accuracy_test = model_object.evaluate(visual_test_cnn, label_test, verbose=0)[1]

        # 保存 CNN 模型
        model_save_path = os.path.join(model_directory, "visual_cnn_model.h5")
        model_object.save(model_save_path)

        classes = np.unique(visual_labels)
        np.save(model_save_path + ".classes.npy", classes)
        print("[Saved] visual_cnn_model.h5")

        # 保存 test set（供 AV_008 使用）
        np.save(os.path.join(feature_directory, "X_visual_test.npy"), visual_test)
        np.save(os.path.join(feature_directory, "y_visual_test.npy"), label_test)
        np.save(os.path.join(feature_directory, "visual_test_paths.npy"), path_test)
        print("[Saved] Test split (X/y/path)")

        # ===========================
        # CNN: 绘制 Accuracy / Loss 曲线
        # ===========================
        training_accuracy = history.history["accuracy"]
        validation_accuracy = history.history["val_accuracy"]
        training_loss = history.history["loss"]
        validation_loss = history.history["val_loss"]

        figure_1 = plt.figure(figsize=(10, 4))

        # --- Accuracy ---
        subplot_1 = figure_1.add_subplot(1, 2, 1)
        subplot_1.plot(training_accuracy, label="train_acc")
        subplot_1.plot(validation_accuracy, label="val_acc")
        subplot_1.set_title("CNN Accuracy Curve")
        subplot_1.set_xlabel("Epoch")
        subplot_1.set_ylabel("Accuracy")
        subplot_1.legend()

        # --- Loss ---
        subplot_2 = figure_1.add_subplot(1, 2, 2)
        subplot_2.plot(training_loss, label="train_loss")
        subplot_2.plot(validation_loss, label="val_loss")
        subplot_2.set_title("CNN Loss Curve")
        subplot_2.set_xlabel("Epoch")
        subplot_2.set_ylabel("Loss")
        subplot_2.legend()

        plt.tight_layout()
        plt.show()

        # ===========================
        # CNN Confusion Matrix
        # ===========================
        predicted_logits = model_object.predict(visual_test_cnn)
        predicted_labels = np.argmax(predicted_logits, axis=1)


        # 画 confusion matrix
        confusion_matrix_values = confusion_matrix(label_test, predicted_labels)

        plt.figure(figsize=(8, 6))

        display_object = ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix_values,
            display_labels=speaker_names
        )

        display_object.plot(
            cmap="Blues",
            colorbar=True
        )

        # 完全照 A_003 的做法来调 tick 样式
        plt.setp(
            display_object.ax_.get_xticklabels(),
            rotation=60,
            ha="right",
            rotation_mode="anchor",
            fontsize=8
        )
        plt.setp(display_object.ax_.get_yticklabels(), fontsize=9)

        plt.title("CNN Confusion Matrix (Test Set)")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")

        plt.tight_layout()
        plt.show()

        # validation
        predicted_logits_val = model_object.predict(visual_validation_cnn)
        predicted_labels_val = np.argmax(predicted_logits_val, axis=1)

        confusion_matrix_values_val = confusion_matrix(label_validation, predicted_labels_val)
        plt.figure(figsize=(8, 6))

        plot_object_val = ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix_values_val,
            display_labels=speaker_names
        )

        # 绘图（保持内部 axes，不手动改 tick 位置）
        plot_object_val.plot(
            cmap="Purples",
            colorbar=True
        )

        # 让 X 轴名字排版方式与 audio 版本完全一致
        plt.setp(
            plot_object_val.ax_.get_xticklabels(),
            rotation=60,
            ha="right",
            rotation_mode="anchor",
            fontsize=8
        )
        plt.setp(plot_object_val.ax_.get_yticklabels(), fontsize=9)

        plt.title("CNN Confusion Matrix (Validation Set)")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")

        plt.tight_layout()
        plt.show()



    else:
        # 传统 ML 模型
        model_object.fit(visual_train_scaled, label_train)

        accuracy_validation = accuracy_score(label_validation, model_object.predict(visual_validation_scaled))
        accuracy_test = accuracy_score(label_test, model_object.predict(visual_test_scaled))

    validation_results[model_name] = accuracy_validation
    test_results[model_name] = accuracy_test

    print(f"Validation Accuracy = {accuracy_validation:.4f}")
    print(f"Test Accuracy       = {accuracy_test:.4f}")



# ======================================================
# 输出最终比较结果
# ======================================================
print("\n====================== 最终验证结果 ======================")
for model_name, acc in validation_results.items():
    print(f"{model_name:25s} : {acc:.4f}")

print("\n====================== 最终测试结果 ======================")
for model_name, acc in test_results.items():
    print(f"{model_name:25s} : {acc:.4f}")


def plot_visual_test_results(test_results_dict, save_path="./figure/visual_model_comparison/visual_model_comparison.png"):
    """
    Draws a simple bar chart comparing test accuracy of visual-only classifiers.
    Saves the figure to the specified path.
    """
    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    model_names = list(test_results_dict.keys())
    accuracies = [test_results_dict[m] for m in model_names]

    # Plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color="#6A5ACD", alpha=0.85)  # clean purple-blue aesthetic

    # # Add accuracy text labels on top of bars
    # for bar, acc in zip(bars, accuracies):
    #     height = bar.get_height()
    #     plt.text(bar.get_x() + bar.get_width()/2,
    #              height + 0.005,
    #              f"{acc:.2f}",
    #              ha="center",
    #              va="bottom",
    #              fontsize=11)

    # 调整 x 轴标签：旋转 + 自动换行
    plt.xticks(rotation=20, ha='right')

    plt.ylim(0, 1.0)
    plt.title("Visual-only Classifier Performance (Test Accuracy)")
    plt.ylabel("Test Accuracy")

    # 在柱子上方标数字
    for i, (name, acc) in enumerate(test_results.items()):
        plt.text(i, acc + 0.02, f"{acc:.2f}", ha='center', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()






# ===============================================================
# Auto-generate the figure AFTER test_results are computed
# (This call is safe & does not change any part of your pipeline)
# ===============================================================
try:
    plot_visual_test_results(test_results)
except Exception as e:
    print("[WARN] Could not generate visual model comparison plot:", e)





