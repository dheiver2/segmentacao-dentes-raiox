import os
import time
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import albumentations as A
import tensorflow as tf
from sklearn.metrics import f1_score

from images_prepare import pre_images
from masks_prepare import pre_splitted_masks
from model import UNET
from CCA_Analysis import CCA_Analysis

RESIZE = (256, 256)
AUG_ROUNDS = 2
EPOCHS = 20
BATCH_SIZE = 8

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

t_start = time.time()

print("== 1/6: Preparando imagens ==", flush=True)
path = "./Data"
X, X_sizes = pre_images(RESIZE, path, True)

print("== 2/6: Preparando mascaras ==", flush=True)
Y = pre_splitted_masks(path="./Custom_Masks")
Y = np.array([cv2.resize(Y[i], RESIZE, interpolation=cv2.INTER_NEAREST) for i in range(Y.shape[0])])
Y = np.reshape(Y, (Y.shape[0], RESIZE[0], RESIZE[1], 1))

X = np.float32(X / 255)
Y = np.float32(Y / 255)

n_train = 105
x_train = X[:n_train, :, :, :]
y_train = Y[:n_train, :, :, :]
x_test = X[n_train:, :, :, :]
y_test = Y[n_train:, :, :, :]

print(f"Treino: {x_train.shape[0]} imagens | Teste: {x_test.shape[0]} imagens", flush=True)

print("== 3/6: Aumento de dados (augmentation) ==", flush=True)
aug = A.Compose([
    A.OneOf([A.RandomCrop(width=RESIZE[0], height=RESIZE[1]),
             A.PadIfNeeded(min_height=RESIZE[1], min_width=RESIZE[0], p=0.5)], p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
    A.Compose([A.RandomScale(scale_limit=(-0.15, 0.15), p=1, interpolation=1),
               A.PadIfNeeded(RESIZE[1], RESIZE[0], border_mode=cv2.BORDER_CONSTANT),
               A.Resize(RESIZE[1], RESIZE[0], cv2.INTER_NEAREST)], p=0.5),
    A.ShiftScaleRotate(shift_limit=0.325, scale_limit=0.15, rotate_limit=15, border_mode=cv2.BORDER_CONSTANT, p=1),
    A.Rotate(15, p=0.5),
    A.Blur(blur_limit=1, p=0.5),
    A.Downscale(scale_min=0.15, scale_max=0.25, p=0.5),
    A.GaussNoise(var_limit=(0.05, 0.1), mean=0, per_channel=True, p=0.5),
    A.HorizontalFlip(p=0.25),
])

x_train1 = np.copy(x_train)
y_train1 = np.copy(y_train)
for round_i in range(AUG_ROUNDS):
    x_aug2 = np.copy(x_train1)
    y_aug2 = np.copy(y_train1)
    for i in range(len(x_train1)):
        augmented = aug(image=x_train1[i, :, :, :], mask=y_train1[i, :, :, :])
        x_aug2[i, :, :, :] = augmented["image"]
        y_aug2[i, :, :, :] = augmented["mask"]
    x_train = np.concatenate((x_train, x_aug2))
    y_train = np.concatenate((y_train, y_aug2))
    print(f"  rodada de augmentation {round_i+1}/{AUG_ROUNDS} concluida - total treino: {x_train.shape[0]}", flush=True)

print("== 4/6: Treinando o modelo U-Net ==", flush=True)
model = UNET(input_shape=(RESIZE[0], RESIZE[1], 1), last_activation="sigmoid")
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=2)

model.save(os.path.join(RESULTS_DIR, "dental_xray_seg.h5"))

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"])
plt.title("Loss durante o treino")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"])
plt.title("Acuracia durante o treino")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "training_history.png"), dpi=150)
plt.close()

print("== 5/6: Avaliando no conjunto de teste ==", flush=True)
predict_img = model.predict(x_test)

predict_img1 = (predict_img > 0.25) * 1
y_test1 = (y_test > 0.25) * 1
f1 = f1_score(predict_img1.flatten(), y_test1.flatten(), average="micro")
print(f"F1 score (micro): {f1}", flush=True)

n_show = min(4, x_test.shape[0])
fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show))
if n_show == 1:
    axes = np.expand_dims(axes, 0)
for i in range(n_show):
    axes[i, 0].imshow(x_test[i, :, :, 0], cmap="gray")
    axes[i, 0].set_title("Raio-X original")
    axes[i, 0].axis("off")
    axes[i, 1].imshow(y_test[i, :, :, 0], cmap="gray")
    axes[i, 1].set_title("Mascara real")
    axes[i, 1].axis("off")
    axes[i, 2].imshow(predict_img[i, :, :, 0], cmap="gray")
    axes[i, 2].set_title("Mascara prevista")
    axes[i, 2].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "amostras_predicoes.png"), dpi=150)
plt.close()

predict = predict_img[0, :, :, 0]
plt.figure(figsize=(10, 5))
plt.title("Mascara Prevista", fontsize=20)
plt.imshow(predict)
plt.axis("off")
plt.savefig(os.path.join(RESULTS_DIR, "predict.png"), dpi=150)
plt.close()
plt.imsave(os.path.join(RESULTS_DIR, "predict_raw.png"), predict)

print("== 6/6: Analise de componentes conectados (contagem de dentes) ==", flush=True)
sample_idx = 105
img_files = sorted(os.listdir("./Data/Images"))
img_name = img_files[min(sample_idx, len(img_files) - 1)]
img = cv2.imread(os.path.join("./Data/Images", img_name))

predict1 = cv2.resize(predict, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LANCZOS4)
mask = np.uint8(predict1 * 255)
_, mask_bin = cv2.threshold(mask, thresh=255 / 2, maxval=255, type=cv2.THRESH_BINARY)
cnts, _ = cv2.findContours(mask_bin, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contour_img = cv2.drawContours(img[:, :, 0].copy(), cnts, -1, (255, 0, 0), 2)
cv2.imwrite(os.path.join(RESULTS_DIR, "contornos.png"), contour_img)

predicted_color = cv2.imread(os.path.join(RESULTS_DIR, "predict_raw.png"))
predicted_color = cv2.resize(predicted_color, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LANCZOS4)
cca_result, teeth_count = CCA_Analysis(img.copy(), predicted_color, 3, 2)
cv2.imwrite(os.path.join(RESULTS_DIR, "cca_resultado.png"), cca_result)

elapsed = time.time() - t_start
summary = {
    "imagem_teste_usada": img_name,
    "f1_score_micro": float(f1),
    "dentes_contados": int(teeth_count),
    "epochs": EPOCHS,
    "resolucao": RESIZE,
    "imagens_treino_apos_augmentation": int(x_train.shape[0]),
    "imagens_teste": int(x_test.shape[0]),
    "tempo_total_segundos": round(elapsed, 1),
}
with open(os.path.join(RESULTS_DIR, "resumo.json"), "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

with open(os.path.join(RESULTS_DIR, "resumo.txt"), "w") as f:
    f.write("Segmentacao de Dentes em Raio-X Panoramico - Resultados\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Modelo: U-Net ({RESIZE[0]}x{RESIZE[1]})\n")
    f.write(f"Epochs de treino: {EPOCHS}\n")
    f.write(f"Imagens de treino (com augmentation): {x_train.shape[0]}\n")
    f.write(f"Imagens de teste: {x_test.shape[0]}\n")
    f.write(f"F1 score (micro) no conjunto de teste: {f1:.4f}\n")
    f.write(f"Dentes contados na imagem de exemplo ({img_name}): {teeth_count}\n")
    f.write(f"Tempo total de execucao: {elapsed/60:.1f} minutos\n")

print(f"CONCLUIDO em {elapsed/60:.1f} minutos. F1={f1:.4f} Dentes={teeth_count}", flush=True)
