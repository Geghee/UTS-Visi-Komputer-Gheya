import cv2
import numpy as np
import os

video_path = 'dataset/video_permen1.mp4' 
output_image_path = 'output/hasil_deteksi.jpg'
output_video_path = 'output/hasil_deteksi_video.mp4' # Path untuk simpan video

cap = cv2.VideoCapture(video_path)

# --- 1. SETUP VIDEOWRITER ---
# Mengambil properti video asli untuk konfigurasi output
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Inisialisasi codec dan objek VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec untuk format .mp4
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
# ----------------------------

# Tuning HSV Final
color_ranges = {
    'Merah':  [([0, 100, 50], [10, 255, 255]), ([170, 100, 50], [180, 255, 255])],
    'Cokelat': [([0, 30, 5], [18, 255, 110])],
    'Kuning': [([18, 80, 150], [32, 255, 255])],
    'Oranye': [([8, 120, 120], [17, 255, 255])],
    'Hijau':  [([36, 40, 40], [89, 255, 255])],
    'Biru':   [([90, 100, 50], [130, 255, 255])]
}


final_frame = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    
    total_count = 0
    counts_per_color = {color: 0 for color in color_ranges.keys()}
    
    for color_name, ranges in color_ranges.items():
        mask = np.zeros(hsv.shape[:2], dtype="uint8")
        for (lower, upper) in ranges:
            m = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.add(mask, m)
        
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 80: 
                total_count += 1
                counts_per_color[color_name] += 1
                
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, color_name, (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
    # --- BAGIAN TAMPILAN REKAPITULASI ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (180, 190), (0, 0, 0), -1) 
    alpha = 0.5 
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.putText(frame, f"Total: {total_count}", (20, 35), 
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2)
    
    y_position = 65
    for clr, count in counts_per_color.items():
        text = f"- {clr}: {count}"
        cv2.putText(frame, text, (20, y_position), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_position += 20
    # ------------------------------------

    # --- 2. TULIS FRAME KE VIDEO ---
    out.write(frame) # Menyimpan frame yang sudah ada bounding box & teks
    # -------------------------------

    cv2.imshow('UTS Computer Vision - Candy Counter', frame)
    final_frame = frame
    
    if cv2.waitKey(20) & 0xFF == ord('q'):
        break

# Simpan foto terakhir
if final_frame is not None:
    if not os.path.exists('output'):
        os.makedirs('output')
    cv2.imwrite(output_image_path, final_frame)
    print(f"Gambar terakhir disimpan di: {output_image_path}")

# --- 3. SELESAI & RELEASE ---
cap.release()
out.release() # WAJIB ditutup agar file video tidak rusak
cv2.destroyAllWindows()
print(f"Video hasil deteksi berhasil disimpan di: {output_video_path}")