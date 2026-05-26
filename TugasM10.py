import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
import pytesseract

# LOAD IMAGE
imgA = cv2.imread('Citra A.png', 0)
imgB = cv2.imread('Citra B.png', 0)

if imgA is None or imgB is None:
    print("ERROR: Periksa path gambar!")
    exit()

# THRESHOLD AWAL
_, binA = cv2.threshold(imgA, 127, 255, cv2.THRESH_BINARY)
_, binB = cv2.threshold(imgB, 127, 255, cv2.THRESH_BINARY)

# METRICS OCR
def noise_ratio(img):
    total = img.size
    white = np.sum(img == 255)
    return 1 - (white / total)

def edge_density(img):
    edges = cv2.Canny(img, 100, 200)
    return np.sum(edges > 0) / img.size

def count_components(img):
    num_labels, _ = cv2.connectedComponents(img)
    return num_labels - 1

# OCR PREPROCESSING
def ocr_preprocess_eval(img):
    start = time.time()

    _, img_bin = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    clean = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    end = time.time()

    return clean, noise_ratio(clean), edge_density(clean), count_components(clean), end - start

def ocr_text(img):
    return pytesseract.image_to_string(img, config='--psm 6')

def text_cleaning(text):
    return "".join(text.split())

def ocr_accuracy(gt, pred):
    gt = text_cleaning(gt)
    pred = text_cleaning(pred)

    if len(gt) == 0:
        return 0

    same = sum(1 for a, b in zip(gt, pred) if a == b)

    return same / len(gt)

# STRUCTURING ELEMENT
sizes = [3, 5, 7]

shapes = {
    "square": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
    "ellipse": cv2.MORPH_ELLIPSE
}

# IoU EVALUATION
def evaluate(original, processed):
    intersection = np.logical_and(original, processed)
    union = np.logical_or(original, processed)

    return np.sum(intersection) / np.sum(union)

results = []

# EXPERIMENT
fig, axes = plt.subplots(len(sizes), len(shapes) * 2, figsize=(15, 10))

row = 0

for size in sizes:
    col = 0

    for shape_name, shape in shapes.items():
        start = time.time()

        kernel = cv2.getStructuringElement(shape, (size, size))

        procA = cv2.morphologyEx(binA, cv2.MORPH_OPEN, kernel)
        procA = cv2.morphologyEx(procA, cv2.MORPH_CLOSE, kernel)

        procB = cv2.morphologyEx(binB, cv2.MORPH_OPEN, kernel)
        procB = cv2.morphologyEx(procB, cv2.MORPH_CLOSE, kernel)

        end = time.time()

        scoreA = evaluate(binA, procA)
        scoreB = evaluate(binB, procB)

        results.append([
            f"{size}x{size}",
            shape_name,
            scoreA,
            scoreB,
            end - start
        ])

        axes[row, col].imshow(procA, cmap='gray')
        axes[row, col].set_title(f"A {shape_name}-{size}")
        axes[row, col].axis('off')

        axes[row, col + 1].imshow(procB, cmap='gray')
        axes[row, col + 1].set_title(f"B {shape_name}-{size}")
        axes[row, col + 1].axis('off')

        col += 2

    row += 1

plt.tight_layout()
plt.show()

# TABEL HASIL
df = pd.DataFrame(results, columns=[
    "Kernel Size",
    "Shape",
    "IoU A",
    "IoU B",
    "Time (s)"
])

print("\n=== HASIL STRUCTURING ELEMENT ===\n")
print(df.to_string(index=False))

# EROSI & DILASI
iterations_list = [1, 2, 3]

fig2, axes2 = plt.subplots(len(iterations_list), 4, figsize=(14, 10))

for i, it in enumerate(iterations_list):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    erosionA = cv2.erode(binA, kernel, iterations=it)
    dilationA = cv2.dilate(binA, kernel, iterations=it)
    boundaryA = cv2.subtract(dilationA, erosionA)

    erosionB = cv2.erode(binB, kernel, iterations=it)
    dilationB = cv2.dilate(binB, kernel, iterations=it)
    boundaryB = cv2.subtract(dilationB, erosionB)

    axes2[i, 0].imshow(erosionA, cmap='gray')
    axes2[i, 0].set_title(f"A Erosi {it}")
    axes2[i, 0].axis('off')

    axes2[i, 1].imshow(dilationA, cmap='gray')
    axes2[i, 1].set_title(f"A Dilasi {it}")
    axes2[i, 1].axis('off')

    axes2[i, 2].imshow(erosionB, cmap='gray')
    axes2[i, 2].set_title(f"B Erosi {it}")
    axes2[i, 2].axis('off')

    axes2[i, 3].imshow(boundaryB, cmap='gray')
    axes2[i, 3].set_title(f"B Boundary {it}")
    axes2[i, 3].axis('off')

plt.tight_layout()
plt.show()

# OPERASI MAJEMUK
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

fig3, axes3 = plt.subplots(2, 5, figsize=(18, 8))

ops = [
    ("Opening", cv2.MORPH_OPEN),
    ("Closing", cv2.MORPH_CLOSE),
    ("Gradient", cv2.MORPH_GRADIENT),
    ("TopHat", cv2.MORPH_TOPHAT),
    ("BlackHat", cv2.MORPH_BLACKHAT)
]

for j, (name, op) in enumerate(ops):
    axes3[0, j].imshow(cv2.morphologyEx(binA, op, kernel), cmap='gray')
    axes3[0, j].set_title(f"A {name}")
    axes3[0, j].axis('off')

    axes3[1, j].imshow(cv2.morphologyEx(binB, op, kernel), cmap='gray')
    axes3[1, j].set_title(f"B {name}")
    axes3[1, j].axis('off')

plt.tight_layout()
plt.show()

# OCR EVALUATION
print("\n=== OCR PREPROCESSING ===\n")

noise_before = noise_ratio(binA)
edge_before = edge_density(binA)
comp_before = count_components(binA)

processed, noise_after, edge_after, comp_after, t = ocr_preprocess_eval(imgA)

fig_ocr, ax_ocr = plt.subplots(1, 3, figsize=(15, 5))

ax_ocr[0].imshow(imgA, cmap='gray')
ax_ocr[0].set_title("Original")
ax_ocr[0].axis('off')

ax_ocr[1].imshow(binA, cmap='gray')
ax_ocr[1].set_title("Threshold")
ax_ocr[1].axis('off')

ax_ocr[2].imshow(processed, cmap='gray')
ax_ocr[2].set_title("After Morphology")
ax_ocr[2].axis('off')

plt.show()

print("\n=== OCR EVALUATION ===\n")

# isi teks asli (ground truth) dari gambar kamu
ground_truth = input("Masukkan teks asli (ground truth): ")

text_before = ocr_text(imgA)
text_after = ocr_text(processed)

acc_before = ocr_accuracy(ground_truth, text_before)
acc_after = ocr_accuracy(ground_truth, text_after)

print("\n--- HASIL OCR ---")

print("\nTeks Sebelum:\n", text_before)
print("\nTeks Sesudah:\n", text_after)

print(f"\nAkurasi Sebelum : {acc_before:.4f}")
print(f"Akurasi Sesudah : {acc_after:.4f}")

print("SEBELUM:")
print(f"Noise   : {noise_before:.4f}")
print(f"Edge    : {edge_before:.4f}")
print(f"Komponen: {comp_before}")

print("\nSESUDAH:")
print(f"Noise   : {noise_after:.4f}")
print(f"Edge    : {edge_after:.4f}")
print(f"Komponen: {comp_after}")
print(f"Waktu   : {t:.4f} detik")

# WATERSHED COUNTING
def watershed_count(img):
    start = time.time()

    kernel = np.ones((3, 3), np.uint8)

    opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=1)

    sure_bg = cv2.dilate(opening, kernel, iterations=2)

    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

    _, sure_fg = cv2.threshold(dist, 0.25 * dist.max(), 255, 0)

    sure_fg = cv2.dilate(np.uint8(sure_fg), kernel, iterations=1)

    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1

    markers[unknown == 255] = 0

    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    markers = cv2.watershed(img_color, markers)

    unique_labels = np.unique(markers)

    count = len([l for l in unique_labels if l > 1])

    end = time.time()

    return count, end - start, markers

# OBJECT COUNTING
print("\n=== OBJECT COUNTING (WATERSHED) ===\n")

manual = int(input("Masukkan jumlah objek manual: "))

auto, t, markers = watershed_count(binB)

acc = 1 - abs(manual - auto) / manual

print(f"Manual : {manual}")
print(f"Auto   : {auto}")
print(f"Akurasi: {acc:.4f}")
print(f"Waktu  : {t:.4f} detik")

# VISUALISASI OCR + WATERSHED
fig_all, ax_all = plt.subplots(2, 3, figsize=(15, 10))

ax_all[0, 0].imshow(imgA, cmap='gray')
ax_all[0, 0].set_title("Original")
ax_all[0, 0].axis('off')

ax_all[0, 1].imshow(binA, cmap='gray')
ax_all[0, 1].set_title("Threshold")
ax_all[0, 1].axis('off')

ax_all[0, 2].imshow(processed, cmap='gray')
ax_all[0, 2].set_title("After Morphology")
ax_all[0, 2].axis('off')

boundary = markers == -1

img_color = cv2.cvtColor(binB, cv2.COLOR_GRAY2BGR)

img_color[boundary] = [255, 0, 0]

ax_all[1, 0].imshow(binB, cmap='gray')
ax_all[1, 0].set_title("Original B")
ax_all[1, 0].axis('off')

ax_all[1, 1].imshow(img_color)
ax_all[1, 1].set_title("Watershed Boundary")
ax_all[1, 1].axis('off')

label_img = np.uint8(255 * (markers / np.max(markers)))

ax_all[1, 2].imshow(label_img, cmap='jet')
ax_all[1, 2].set_title("Label Map")
ax_all[1, 2].axis('off')

plt.tight_layout()
plt.show()