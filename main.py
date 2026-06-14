import cv2
import numpy as np
from scipy.spatial import KDTree

def process_pixel_art(source_path, target_path, output_path, resolution=(200, 200)):
    print("--- Memulai Proses Pixel Reconstitution ---")
    
    # 1. Load Gambar
    img_source = cv2.imread(source_path)
    img_target = cv2.imread(target_path)
    
    if img_source is None or img_target is None:
        print("Error: Gambar tidak ditemukan!")
        return

    # 2. Resize agar jumlah pixel sama dan proses lebih ringan
    # Kita pakai resolusi kecil dulu (misal 200x200) untuk ngetes speed
    img_source = cv2.resize(img_source, resolution)
    img_target = cv2.resize(img_target, resolution)

    # 3. Flatten pixel menjadi list 1D (Gudang Warna)
    # OpenCV pakai BGR, kita ambil semua pixel dari Foto A
    source_pixels = img_source.reshape(-1, 3).astype(np.float32)
    target_pixels = img_target.reshape(-1, 3).astype(np.float32)

    print(f"Mengolah {len(source_pixels)} pixel...")

    # 4. Bangun KD-Tree dari Foto A (Sumber Warna)
    # Ini biar pencarian warna terdekat secepat kilat
    tree = KDTree(source_pixels)

    # 5. Matching Logic
    # Kita buat array kosong untuk menampung hasil
    output_pixels = np.zeros_like(target_pixels)
    
    # Mask untuk menandai pixel mana yang sudah terpakai (Unique Usage)
    used_indices = set()

    print("Menyusun ulang pixel... Mohon tunggu.")
    
    for i, target_color in enumerate(target_pixels):
        # Cari beberapa kandidat warna terdekat (misal 100 terdekat)
        # Kenapa 100? Karena kalau yang paling dekat sudah 'used', kita ambil urutan ke-2, dst.
        distances, indices = tree.query(target_color, k=100) 
        
        found = False
        for idx in indices:
            if idx not in used_indices:
                output_pixels[i] = source_pixels[idx]
                used_indices.add(idx)
                found = True
                break
        
        # Jika 100 kandidat sudah terpakai semua (jarang terjadi di awal), 
        # ambil sembarang yang belum terpakai (fallback)
        if not found:
            # Ini part yang agak tricky kalau mau bener-bener akurat 1:1
            # Untuk MVP, kita biarkan saja atau ambil index sisa
            pass

        if i % 5000 == 0:
            print(f"Progress: {i}/{len(target_pixels)} pixel selesai.")

    # 6. Reshape kembali ke bentuk gambar 2D
    result_img = output_pixels.reshape(resolution[1], resolution[0], 3).astype(np.uint8)

    # 7. Simpan Hasil
    cv2.imwrite(output_path, result_img)
    print(f"--- Selesai! Hasil disimpan di: {output_path} ---")

if __name__ == "__main__":
    # Ganti nama file sesuai foto yang kamu punya di folder inputs/
    process_pixel_art(
        source_path="inputs/makanan.jpg", 
        target_path="inputs/wajah.jpg", 
        output_path="outputs/hasil_rekon.jpg",
        resolution=(300, 300) # Coba 300x300 dulu biar gak kelamaan
    )