import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import os

INPUT_IMAGE = "images.webp"
OUT_DIR = "DIP_Results"
os.makedirs(OUT_DIR, exist_ok=True)

# 1-2. Read colour image and convert to grayscale
colour = cv2.imread(INPUT_IMAGE)
if colour is None:
    raise FileNotFoundError(f"Could not read {INPUT_IMAGE}. Keep it in the same folder as this script.")

gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
cv2.imwrite(os.path.join(OUT_DIR, "01_grayscale.png"), gray)

# Helper functions
def add_gaussian_noise(image, sigma=20):
    noise = np.random.normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def add_salt_pepper_noise(image, amount=0.05):
    noisy = image.copy()
    total = image.size
    number = int(total * amount)
    rng = np.random.default_rng()
    indices = rng.choice(total, number, replace=False)
    flat = noisy.reshape(-1)
    half = number // 2
    flat[indices[:half]] = 0
    flat[indices[half:]] = 255
    return noisy

def psnr(reference, compared):
    mse = np.mean((reference.astype(np.float64) - compared.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((255.0 ** 2) / mse)

def save_image(filename, image):
    cv2.imwrite(os.path.join(OUT_DIR, filename), image)

def stats(image):
    return (int(np.min(image)), int(np.max(image)),
            float(np.mean(image)), float(np.std(image)))

# 3. Add noise
np.random.seed(42)
gaussian_noisy = add_gaussian_noise(gray, sigma=20)
sp_noisy = add_salt_pepper_noise(gray, amount=0.05)
save_image("02_gaussian_noise.png", gaussian_noisy)
save_image("03_salt_pepper_noise.png", sp_noisy)

# 4-5. Apply filters and calculate PSNR
filters = {
    "Mean_5x5": lambda x: cv2.blur(x, (5, 5)),
    "Gaussian_5x5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
    "Median_5": lambda x: cv2.medianBlur(x, 5),
    "Bilateral": lambda x: cv2.bilateralFilter(x, 9, 75, 75),
}
results = {"Clean_Grayscale": gray}
psnr_rows = []

for noise_name, noisy in [("Gaussian_Noise", gaussian_noisy), ("Salt_Pepper_Noise", sp_noisy)]:
    results[noise_name] = noisy
    psnr_rows.append([noise_name, psnr(gray, noisy)])
    save_image(noise_name + ".png", noisy)
    for filter_name, filter_function in filters.items():
        filtered = filter_function(noisy)
        result_name = noise_name + "_" + filter_name
        results[result_name] = filtered
        save_image(result_name + ".png", filtered)
        psnr_rows.append([result_name, psnr(gray, filtered)])

# 6. Create low-contrast image by mapping full grayscale range to 80-150
low_contrast = np.clip(80 + (gray.astype(np.float32) / 255.0) * 70, 0, 255).astype(np.uint8)
save_image("Low_Contrast_80_150.png", low_contrast)

# 7. Contrast enhancement methods
contrast_stretched = cv2.normalize(low_contrast, None, 0, 255, cv2.NORM_MINMAX)
hist_equalized = cv2.equalizeHist(low_contrast)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_result = clahe.apply(low_contrast)

contrast_results = {
    "Low_Contrast": low_contrast,
    "Contrast_Stretching": contrast_stretched,
    "Global_Histogram_Equalization": hist_equalized,
    "CLAHE": clahe_result,
}
for name, img in contrast_results.items():
    save_image(name + ".png", img)

# 9. Darken colour image; HSV V-channel equalization; separate B, G, R equalization
dark_colour = np.clip(colour.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
hsv = cv2.cvtColor(dark_colour, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
v_equalized = cv2.equalizeHist(v)
hsv_equalized = cv2.merge((h, s, v_equalized))
hsv_result = cv2.cvtColor(hsv_equalized, cv2.COLOR_HSV2BGR)

b, g, r = cv2.split(dark_colour)
b_eq = cv2.equalizeHist(b)
g_eq = cv2.equalizeHist(g)
r_eq = cv2.equalizeHist(r)
bgr_separate_result = cv2.merge((b_eq, g_eq, r_eq))

save_image("Darkened_Colour.png", dark_colour)
save_image("HSV_V_Channel_Equalization.png", hsv_result)
save_image("BGR_Separate_Channel_Equalization.png", bgr_separate_result)

# 8. Statistics for grayscale and contrast outputs
stat_images = {
    **results,
    **contrast_results,
    "Darkened_Colour_Gray": cv2.cvtColor(dark_colour, cv2.COLOR_BGR2GRAY),
    "HSV_V_Equalized_Gray": cv2.cvtColor(hsv_result, cv2.COLOR_BGR2GRAY),
    "BGR_Separate_Equalized_Gray": cv2.cvtColor(bgr_separate_result, cv2.COLOR_BGR2GRAY),
}
with open(os.path.join(OUT_DIR, "image_statistics.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Image", "Minimum", "Maximum", "Mean", "Standard_Deviation"])
    for name, img in stat_images.items():
        mn, mx, mean, std = stats(img)
        writer.writerow([name, mn, mx, f"{mean:.4f}", f"{std:.4f}"])

with open(os.path.join(OUT_DIR, "psnr_values.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Image", "PSNR_dB"])
    for name, value in psnr_rows:
        writer.writerow([name, "Infinity" if np.isinf(value) else f"{value:.4f}"])

# Image + histogram plotting utility
def save_image_histogram_grid(items, filename, colour_mode=False):
    count = len(items)
    fig, axes = plt.subplots(count, 2, figsize=(10, 3.4 * count))
    if count == 1:
        axes = np.array([axes])
    for row, (name, img) in enumerate(items):
        if img.ndim == 2:
            axes[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
            hist_img = img
        else:
            axes[row, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            hist_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        axes[row, 0].set_title(name)
        axes[row, 0].axis("off")
        axes[row, 1].hist(hist_img.ravel(), bins=256, range=(0, 256))
        axes[row, 1].set_title("Histogram")
        axes[row, 1].set_xlim(0, 255)
        axes[row, 1].set_xlabel("Pixel intensity")
        axes[row, 1].set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=150)
    plt.close(fig)

# Plot all filtered/noisy grayscale images with histograms
noise_filter_items = [("Original Grayscale", gray),
                      ("Gaussian Noise", gaussian_noisy)]
noise_filter_items += [(name, img) for name, img in results.items()
                       if name.startswith("Gaussian_Noise_")]
noise_filter_items += [("Salt & Pepper Noise", sp_noisy)]
noise_filter_items += [(name, img) for name, img in results.items()
                       if name.startswith("Salt_Pepper_Noise_")]
save_image_histogram_grid(noise_filter_items, "Noise_and_Filter_Histograms.png")

contrast_items = [(name, img) for name, img in contrast_results.items()]
save_image_histogram_grid(contrast_items, "Contrast_Enhancement_Histograms.png")

colour_items = [("Original Colour", colour), ("Darkened Colour", dark_colour),
                ("HSV V Channel Equalized", hsv_result),
                ("BGR Channels Equalized Separately", bgr_separate_result)]
save_image_histogram_grid(colour_items, "Colour_Equalization_Histograms.png")

# One contact sheet of key results
key_items = [
    ("Original", colour), ("Grayscale", gray),
    ("Gaussian Noise", gaussian_noisy), ("Salt & Pepper", sp_noisy),
    ("Low Contrast", low_contrast), ("Contrast Stretching", contrast_stretched),
    ("Histogram Equalization", hist_equalized), ("CLAHE", clahe_result),
    ("Darkened Colour", dark_colour), ("HSV V Equalized", hsv_result),
    ("BGR Separate Equalization", bgr_separate_result)
]
fig, axes = plt.subplots(4, 3, figsize=(15, 16))
for ax, (name, img) in zip(axes.ravel(), key_items):
    if img.ndim == 2:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(name)
    ax.axis("off")
for ax in axes.ravel()[len(key_items):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "All_Results_Contact_Sheet.png"), dpi=160)
plt.close(fig)

print("Practical completed successfully.")
print("Results saved in:", OUT_DIR)
print("PSNR values:")
for name, value in psnr_rows:
    print(f"{name}: {'Infinity' if np.isinf(value) else f'{value:.2f} dB'}")
print("Statistics saved in image_statistics.csv")
