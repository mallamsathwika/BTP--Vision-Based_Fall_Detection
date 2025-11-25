import cv2
import math
import time
import threading
from ultralytics import YOLO
import pygame
import numpy as np
import joblib
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders

# ----------------------------------------------------
# EMAIL CONFIG (fill APP PASSWORDS locally; do NOT share)
# ----------------------------------------------------
SEND_EMAIL = True


OUTLOOK_ADDRESS = "s.mallam@iitg.ac.in"
TO_EMAIL = "s.mallam@iitg.ac.in"

# PUT YOUR APP PASSWORDS HERE LOCALLY (DO NOT SHARE)

OUTLOOK_APP_PASSWORD = "4117@mallaM"

# Email flag (do not reset inside loop)
email_sent_for_this_fall = False

# ----------------------------------------------------
# EMAIL FUNCTIONS
# ----------------------------------------------------
def send_email_outlook(image_path):
    msg = MIMEMultipart()
    msg["From"] = OUTLOOK_ADDRESS
    msg["To"] = TO_EMAIL
    msg["Subject"] = "⚠ FALL DETECTED ALERT"

    body = "A fall has been detected and confirmed for more than 10 seconds.\nImage is attached."
    msg.attach(MIMEText(body, "plain"))

    # Attach image
    try:
        with open(image_path, "rb") as attachment:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition",
                            f"attachment; filename=fall_snapshot.jpg")
            msg.attach(part)
    except Exception as e:
        print("⚠ Could not attach image:", e)

    # Send through Outlook SMTP
    try:
        server = smtplib.SMTP("smtp.office365.com", 587)
        server.starttls()
        server.login(OUTLOOK_ADDRESS, OUTLOOK_APP_PASSWORD)
        server.sendmail(OUTLOOK_ADDRESS, TO_EMAIL, msg.as_string())
        server.quit()
        print("📧 Outlook alert sent (with image)!")
    except Exception as e:
        print("❌ Outlook error:", e)


def send_fall_alert_email(frame):
    print("📨 Sending ONE-TIME email alert...")

    image_path = "fall_snapshot.jpg"
    cv2.imwrite(image_path, frame)  # Save snapshot

    send_email_outlook(image_path)



# ----------------------------------------------------
# LOAD ML CLASSIFIER 
# ----------------------------------------------------
try:
    svm_model = joblib.load("fall_svm.pkl")
    scaler = joblib.load("svm_scaler.pkl")
    ML_ENABLED = True
    print("✔ ML Model Loaded")
except:
    ML_ENABLED = False
    print("⚠ ML Model NOT FOUND — Only Level-1  active")


# ----------------------------------------------------
# Audio / alarm setup (pygame)
# ----------------------------------------------------
pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
pygame.mixer.init()

def generate_beep_sound(frequency=1000, duration=0.1, sample_rate=22050):
    frames = int(duration * sample_rate)
    arr = np.zeros((frames, 2), dtype=np.int16)
    for i in range(frames):
        wave = int(4096 * math.sin(2 * math.pi * frequency * i / sample_rate))
        arr[i][0] = wave
        arr[i][1] = wave
    return arr

beep_sound_array = generate_beep_sound()
beep_sound = pygame.sndarray.make_sound(beep_sound_array)

alarm_thread = None
stop_event = threading.Event()

def play_alarm():
    print("🔴 ALARM STARTED")
    try:
        while not stop_event.is_set():
            beep_sound.play()
            if stop_event.wait(0.3):
                break
    finally:
        pygame.mixer.stop()
        print("🟢 ALARM STOPPED")

def start_alarm():
    global alarm_thread
    if alarm_thread is None or not alarm_thread.is_alive():
        stop_event.clear()
        alarm_thread = threading.Thread(target=play_alarm, daemon=True)
        alarm_thread.start()

def stop_alarm():
    global alarm_thread
    if alarm_thread and alarm_thread.is_alive():
        stop_event.set()
        pygame.mixer.stop()
        alarm_thread.join(timeout=1)
        stop_event.clear()

# ----------------------------------------------------
# Video + YOLO setup
# ----------------------------------------------------
VIDEO_PATH = "fall.mp4"          # change to your input
OUTPUT_PATH = "output_fall.mp4"
MODEL_PATH = "yolov8s.pt"
CLASSES_FILE = "classes.txt"

model = YOLO(MODEL_PATH)

# read classnames
classnames = []
with open(CLASSES_FILE, "r") as f:
    classnames = f.read().splitlines()

cap = cv2.VideoCapture(VIDEO_PATH)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if math.isnan(fps) or fps <= 0:
    fps = 25.0
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

cv2.namedWindow("frame", cv2.WINDOW_NORMAL)

# ----------------------------------------------------
# Detection & Level-2 thresholds
# ----------------------------------------------------
CONF_THRESH = 0.80

ASPECT_RATIO_FALL = 0.75
CENTROID_DROP_THRESHOLD = 25
HEIGHT_COLLAPSE_THRESHOLD = 40
ORIENTATION_RATIO_THRESHOLD = 1.2

# Timer / alarm control
fall_start_time = None
fall_threshold_sec = 5    # alarm after 5s
EMAIL_DELAY = 10          # email after 10s
# email_sent_for_this_fall defined above (global-like, but not redefined inside loop)

# State for previous-frame features
prev_centroid_y = None
prev_h = None

# ----------------------------------------------------
# Strict Mode A: ALL conditions must be True
# ----------------------------------------------------
def strict_fall_check(aspect_ratio, dy, dh, orientation_ratio):
    score = 0
    if aspect_ratio <= 0.75:
        score += 2
        # print("score1 = ", score)
    if orientation_ratio >= 1.2:
        score += 2
        # print("score2 = ", score)
    if dy is not None and dy > 5:
        score += 1
        # print("score3 = ", score)
    if dh is not None and dh > 7:
        score += 1
        # print("score4 = ", score)
    # print("Final score = ", score)
    return score >= 3

# ----------------------------------------------------
# RECOVERY USING ASPECT RATIO (ONLY DURING RECOVERY)
# ----------------------------------------------------
RECOVERY_AR_THRESHOLD = 1.1   # aspect ratio above which we consider person standing
RECOVERY_STABLE_FRAMES = 12   # number of consecutive frames AR must exceed threshold
recovery_ar_counter = 0
# Keep last seen aspect ratios for persons in the current frame
last_frame_max_ar = None

# ----------------------------------------------------
# Main loop
# ----------------------------------------------------
try:
    print("Starting fall detection (video):", VIDEO_PATH)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("📹 Video ended - stopping alarm & exiting")
            stop_alarm()
            break

        results = model(frame)
        fall_detected_any = False

        # collect ARs of detected persons this frame (for recovery logic)
        person_ars = []

        # For each YOLO result (works for batch results too)
        for info in results:
            boxes = info.boxes
            for box in boxes:
                # Extract bbox and class/confidence
                try:
                    x1, y1, x2, y2 = box.xyxy[0]
                except Exception:
                    coords = box.xyxy.cpu().numpy()[0]
                    x1, y1, x2, y2 = coords
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # confidence and class
                conf = float(box.conf[0]) if hasattr(box.conf, '__len__') else float(box.conf)
                cls_id = int(box.cls[0]) if hasattr(box.cls, '__len__') else int(box.cls)

                if conf < CONF_THRESH:
                    continue

                if cls_id >= len(classnames):
                    class_name = str(cls_id)
                else:
                    class_name = classnames[cls_id]

                if class_name != 'person':
                    continue

                # compute features
                w = x2 - x1
                h = y2 - y1
                if w == 0:
                    continue

                aspect_ratio = h / float(w)
                orientation_ratio = float(w) / float(h) if h > 0 else 0.0

                centroid_y = (y1 + y2) // 2
                

                # centroid vertical movement dy (positive => moving down on image)
                if prev_centroid_y is None:
                    dy = None
                else:
                    dy = centroid_y - prev_centroid_y

                # height collapse dh (positive => previous height bigger than current => collapsed)
                if prev_h is None:
                    dh = None
                else:
                    dh = prev_h - h

                # Update previous-state for next frame (simple per-frame global)
                prev_centroid_y = centroid_y
                prev_h = h

                # Save this person's aspect ratio for recovery logic decisions
                person_ars.append(aspect_ratio)

                # ---------------------------------------------------------
                # LEVEL-3 ML FALL CLASSIFIER
                # ---------------------------------------------------------
                if ML_ENABLED and dy is not None and dh is not None:
                    area = w * h
                    ml_features = np.array([[aspect_ratio, orientation_ratio, dy, dh, area]])
                    ml_features = scaler.transform(ml_features)
                    try:
                        ml_prediction = svm_model.predict(ml_features)[0]  # 0 or 1
                    except Exception:
                        ml_prediction = 0
                else:
                    ml_prediction = 0

                # ---------------------------------------------------------
                # FINAL DECISION = RULES OR ML
                # ---------------------------------------------------------
                rule_based_fall = strict_fall_check(aspect_ratio, dy, dh, orientation_ratio)

                # -----------------------------
                # RECOVERY OVERRIDE (NEW)
                # If aspect_ratio is high (person vertical while recovering),
                # force no-fall by zeroing ML and clearing rule flag.
                # -----------------------------
                if aspect_ratio > 1.25:
                    rule_based_fall = False
                    ml_prediction = 0

                fall_here = rule_based_fall or (ml_prediction == 1)

                # draw box + label (same style as your original)
                box_color = (0, 255, 0)
                label_text = f"{class_name} {int(conf*100)}%"

                if fall_here:
                    box_color = (0, 0, 255)
                    label_text = "FALL DETECTED"
                    fall_detected_any = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
                cv2.putText(frame, label_text, (x1 + 8, y1 - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 3)

                # debug info (AR, dy, dh) below the box — preserved from your original style
                # show 'None' gracefully for dy/dh
                dy_text = f"{dy}" if dy is not None else "N"
                dh_text = f"{dh}" if dh is not None else "N"

                cv2.putText(frame, f"AR:{aspect_ratio:.2f}", (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                cv2.putText(frame, f"dy:{dy_text}", (x1, y2 + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                cv2.putText(frame, f"dh:{dh_text}", (x1, y2 + 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        # After processing all detections this frame, compute a single AR representative:
        if len(person_ars) > 0:
            # Use the maximum aspect ratio (tallest person) to decide recovery.
            # This is conservative: if any person is tall, we treat recovery as possible.
            last_frame_max_ar = max(person_ars)
        else:
            last_frame_max_ar = None

        # ----------------------------------------------------
        # TIMER + ALARM + EMAIL (with ASPECT-ONLY RECOVERY)
        # ----------------------------------------------------
        if fall_detected_any:
            # Reset aspect-ratio recovery counter because fall is still detected
            recovery_ar_counter = 0

            if fall_start_time is None:
                fall_start_time = time.time()
                print("⚠️  Fall detected — starting timer...")
            else:
                elapsed = time.time() - fall_start_time

                # Start alarm after threshold
                if elapsed >= fall_threshold_sec:
                    start_alarm()

                # Send one-time email after EMAIL_DELAY
                if SEND_EMAIL and (elapsed >= EMAIL_DELAY) and not email_sent_for_this_fall:
                    print("📨 Sending ONE-TIME email alert...")
                    threading.Thread(target=send_fall_alert_email, args=(frame.copy(),), daemon=True).start()
                    email_sent_for_this_fall = True
        else:
            # FALL is NOT detected in current frame.
            # If we had a previous fall in progress (fall_start_time set), enter RECOVERY mode:
            if fall_start_time is not None:
                # Use ONLY aspect ratio for recovery decisions (ignore ML/dy/dh)
                if last_frame_max_ar is not None and last_frame_max_ar > RECOVERY_AR_THRESHOLD:
                    recovery_ar_counter += 1
                else:
                    recovery_ar_counter = 0

                if recovery_ar_counter >= RECOVERY_STABLE_FRAMES:
                    print("✅ Person recovered — stopping alarm & resetting email flag (AR-based recovery)")
                    stop_alarm()
                    fall_start_time = None
                    email_sent_for_this_fall = False
                    recovery_ar_counter = 0
            else:
                # No fall in progress and nothing to do
                recovery_ar_counter = 0

        # write & show
        out.write(frame)
        cv2.imshow("frame", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('t'):  # ESC or 't' to quit
            print("👤 User exit - stopping alarm and exiting...")
            stop_alarm()
            break

except KeyboardInterrupt:
    print("⌨️ Interrupted by user — cleaning up...")

finally:
    # final cleanup
    stop_event.set()
    pygame.mixer.stop()
    try:
        pygame.mixer.quit()
    except Exception:
        pass

    if alarm_thread and alarm_thread.is_alive():
        alarm_thread.join(timeout=2)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✅ Cleanup completed — done.")
