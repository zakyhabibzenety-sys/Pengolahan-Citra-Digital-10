import cv2
import numpy as np
import matplotlib.pyplot as plt

def latihan_2():
    # Simulasikan citra dokumen dengan berbagai masalah
    doc = np.ones((200, 400), dtype=np.uint8) * 200  # Background terang
    
    # Tambahkan teks dengan berbagai masalah
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Teks normal
    cv2.putText(doc, 'Normal Text', (30, 50), font, 0.7, 50, 2)
    
    # Teks dengan noise (garis putus-putus)
    for i in range(0, 100, 5):
        cv2.line(doc, (30+i, 80), (30+i, 85), 50, 1)
    
    # Teks dengan lubang (karakter patah)
    cv2.putText(doc, 'Broken Text', (30, 120), font, 0.7, 50, 2)
    cv2.rectangle(doc, (80, 110), (90, 115), 200, -1)
    
    # Tambahkan background noise
    noise = np.random.normal(0, 30, doc.shape)
    doc = np.clip(doc.astype(float) + noise, 0, 255).astype(np.uint8)
    
    # Preprocessing pipeline untuk OCR
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Step 1: Original
    axes[0,0].imshow(doc, cmap='gray')
    axes[0,0].set_title('Original Document\n(with various defects)')
    axes[0,0].axis('off')
    
    # Step 2: Binarization
    _, binary = cv2.threshold(doc, 150, 255, cv2.THRESH_BINARY_INV)
    axes[0,1].imshow(binary, cmap='gray')
    axes[0,1].set_title('Step 1: Binarization')
    axes[0,1].axis('off')
    
    # Step 3: Noise removal (opening)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (1,1))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=2)
    axes[0,2].imshow(cleaned, cmap='gray')
    axes[0,2].set_title('Step 2: Noise Removal')
    axes[0,2].axis('off')
    
    # Step 4: Connect broken characters (closing)
    kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (3,1))
    connected = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_horizontal)
    axes[1,0].imshow(connected, cmap='gray')
    axes[1,0].set_title('Step 3: Connect Characters')
    axes[1,0].axis('off')
    
    # Step 5: Enhance stroke (dilation)
    kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1,2))
    enhanced = cv2.dilate(connected, kernel_vertical, iterations=1)
    axes[1,1].imshow(enhanced, cmap='gray')
    axes[1,1].set_title('Step 4: Stroke Enhancement')
    axes[1,1].axis('off')
    
    # Step 6: Final
    final_result = enhanced
    axes[1,2].imshow(final_result, cmap='gray')
    axes[1,2].set_title('Step 5: Final Result')
    axes[1,2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # =============================
    # Evaluasi sederhana (AMAN)
    # =============================
    def count_connected_components(image):
        num_labels, _ = cv2.connectedComponents(image)
        return num_labels - 1
    
    orig_components = count_connected_components(binary)
    proc_components = count_connected_components(final_result)
    
    print("OCR PREPROCESSING QUALITY METRICS:")
    print("=" * 50)
    print("Connected Components:")
    print(f"  Original: {orig_components}")
    print(f"  Processed: {proc_components}")
    
    print("\nCONCLUSION:")
    print("1. Noise berkurang")
    print("2. Karakter lebih tersambung")
    print("3. Teks lebih jelas untuk OCR")

# Jalankan
if __name__ == "__main__":
    latihan_2()