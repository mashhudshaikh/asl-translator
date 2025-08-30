import cv2
import os
import time
import platform

def beep():
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.Beep(1000, 200)
    else:
        os.system('play -nq -t alsa synth 0.2 sine 1000')

def countdown(cap, label):
    for i in range(3, 0, -1):
        ret, frame = cap.read()
        if not ret:
            continue
        msg = f"Label: {label} - Starting in {i}"
        cv2.putText(frame, msg, (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
        cv2.imshow("Data Collection", frame)
        cv2.waitKey(1000)
        beep()

def collect_images(label, cap):
    label_dir = os.path.join('data', label)
    os.makedirs(label_dir, exist_ok=True)
    
    print(f"\n✋ Prepare for label '{label}'...")
    countdown(cap, label)

    frame_count = 0
    max_frames = 100

    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            continue

        img_path = os.path.join(label_dir, f"{frame_count}.jpg")
        cv2.imwrite(img_path, frame)
        frame_count += 1

        cv2.putText(frame, f"Collecting: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
        cv2.putText(frame, f"Images: {frame_count}/{max_frames}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 100, 255), 2)

        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False

    print(f"✅ Image collection for '{label}' complete.")
    return True

# --- Main Program ---
cap = cv2.VideoCapture(0)  # Change to 0 if camera index 2 doesn't work
print("📷 Camera started. Press 'q' anytime to quit.")

# Loop through A–Z skipping J and Z
for label in [chr(c) for c in range(ord('A'), ord('Z') + 1) if chr(c) not in ['J', 'Z']]:
    keep_running = collect_images(label, cap)
    if not keep_running:
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Image data collection session completed.")
