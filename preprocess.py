import os
import cv2
import numpy as np

def crop_image_from_gray(img, tol=7):
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray_img > tol
        if not mask.any():
            return img
        check_shape = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape
        if check_shape[0] == 0:
            return img
        img1 = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
        img2 = img[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
        img3 = img[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
        return np.stack([img1, img2, img3], axis=-1)
    return img

def preprocess_and_save(src_dir, dst_dir, img_size=224):
    os.makedirs(dst_dir, exist_ok=True)
    count = 0
    for root, dirs, files in os.walk(src_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(root, file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                cropped = crop_image_from_gray(img)
                resized = cv2.resize(cropped, (img_size, img_size))
                enhanced = cv2.addWeighted(resized, 4, cv2.GaussianBlur(resized, (0, 0), 10), -4, 128)
                rel_path = os.path.relpath(root, src_dir)
                save_folder = os.path.join(dst_dir, rel_path)
                os.makedirs(save_folder, exist_ok=True)
                enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(save_folder, file), enhanced_bgr)
                count += 1
    print(f"\nSuccess! Total {count} images preprocessed and saved in '{dst_dir}'.")

if __name__ == '__main__':
    RAW_DIR = 'dataset/raw_images'
    PROCESSED_DIR = 'dataset/processed_images'
    preprocess_and_save(RAW_DIR, PROCESSED_DIR)