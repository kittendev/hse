from ultralytics import YOLO
from deepface import DeepFace
import cv2
from datetime import datetime
from pathlib import Path
import numpy as np
import time

from config import *
# ✅ TAMBAH: Import database functions
from database import (
    log_attendance_by_name,
    get_or_create_employee,
    database_ready
)

class SimpleHSE:
    """Sistem HSE sederhana untuk deteksi PPE dan face recognition"""
    
    def __init__(self):
        print("🔄 Loading YOLO model...")
        self.yolo = YOLO(MODEL_PATH)
        
        print("🔄 Loading known faces...")
        self.load_known_faces()
        print(f"✅ Loaded {len(self.known_face_encodings)} known faces")
        
        # ✅ UBAH: Database setup sebagai pengganti CSV
        self.setup_database()
        
        # Variables untuk tracking
        self.frame_count = 0
        self.today_attendees = set()
        self.tracked_person = {
            'box': None,
            'name': None,
            'last_frame': 0,
            'size': None,
            'center': None
        }
        
        # Variables untuk tampilan attendance dan FPS
        self.attendance_display = {
            'name': None,
            'start_time': None,
            'duration': ATTENDANCE_DISPLAY_SECONDS
        }
        self.fps_counter = {
            'frames': 0,
            'start_time': time.time(),
            'current_fps': 0
        }
    
    def setup_database(self):
        """Setup database connection - SIMPLE CHECK"""
        if database_ready:
            print("✅ Database connection ready")
        else:
            print("⚠️ Database not ready - will fallback to file logging")

    def _load_faces_from_folder(self):
        """Fallback: Load faces from folder"""
        print("📁 Loading faces from folder...")
        known_faces_dir = Path("known_faces")
        
        if not known_faces_dir.exists():
            print("⚠️ No known_faces folder found")
            return
        
        for face_file in known_faces_dir.glob("*.jpg"):
            try:
                # Simple file-based loading
                name = face_file.stem
                self.known_face_names.append(name)
                # Dummy embedding for now
                self.known_face_encodings.append(np.zeros(128))
                print(f"📁 Loaded {name} from folder")
            except Exception as e:
                print(f"❌ Error loading {face_file}: {e}")
    
    def load_known_faces(self):
        """Load known faces with binary embedding support"""
        self.known_face_encodings = []
        self.known_face_names = []
        
        if database_ready:
            try:
                from database import get_all_employees, binary_to_embedding
                employees = get_all_employees()
                
                for emp in employees:
                    if emp.face_embedding:
                        # ✅ FIXED: Convert binary back to numpy array
                        embedding = binary_to_embedding(emp.face_embedding)
                        if embedding is not None:
                            self.known_face_encodings.append(embedding)
                            self.known_face_names.append(emp.name)
                
                print(f"✅ Loaded {len(self.known_face_encodings)} face embeddings from database")
                
            except Exception as e:
                print(f"❌ Database face loading failed: {e}")
                self._load_faces_from_folder()  # Fallback
        else:
            self._load_faces_from_folder()
        
    def detect_objects(self, frame):
        """Deteksi Person, Helmet, dan Vest dengan YOLO"""
        results = self.yolo(frame, verbose=False, conf=CONFIDENCE_THRESHOLD, device="cuda")
        
        persons = []
        helmets = []
        vests = []
        
        # Parse hasil deteksi YOLO
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    detection = {
                        'box': (x1, y1, x2, y2),
                        'conf': conf
                    }
                    
                    if class_id == 0:    # Person
                        persons.append(detection)
                    elif class_id == 1:  # Helmet
                        helmets.append(detection)
                    elif class_id == 2:  # Vest
                        vests.append(detection)
        
        return persons, helmets, vests
    
    def check_ppe_complete(self, person_box, helmets, vests):
        """Cek apakah person memiliki PPE lengkap (helmet + vest)"""
        
        def calculate_overlap(box1, box2):
            """Hitung persentase overlap antara dua box"""
            x1_1, y1_1, x2_1, y2_1 = box1
            x1_2, y1_2, x2_2, y2_2 = box2
            
            # Hitung area intersection
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return 0.0  # Tidak ada overlap
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
            
            return intersection / box1_area if box1_area > 0 else 0.0
        
        # Cek apakah ada helmet yang overlap dengan person
        has_helmet = any(
            calculate_overlap(helmet['box'], person_box) >= OVERLAP_THRESHOLD
            for helmet in helmets
        )
        
        # Cek apakah ada vest yang overlap dengan person
        has_vest = any(
            calculate_overlap(vest['box'], person_box) >= OVERLAP_THRESHOLD
            for vest in vests
        )
        
        return has_helmet and has_vest
    
    def recognize_face(self, frame, person_box):
        """Face recognition pada crop person dengan DeepFace"""
        if not self.known_face_encodings or not self.known_face_names:
            return None
        
        try:
            # Crop area person dengan margin
            x1, y1, x2, y2 = person_box
            h, w = frame.shape[:2]
            
            # Tambah margin 20% untuk better face detection
            margin_w = int((x2 - x1) * 0.2)
            margin_h = int((y2 - y1) * 0.2)
            
            crop_x1 = max(0, x1 - margin_w)
            crop_y1 = max(0, y1 - margin_h)
            crop_x2 = min(w, x2 + margin_w)
            crop_y2 = min(h, y2 + margin_h)
            
            person_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            
            if person_crop.size == 0:
                return None
            
            # Save crop ke temporary file (DeepFace butuh file path)
            temp_path = "temp_person_crop.jpg"
            cv2.imwrite(temp_path, person_crop)
            
            # Extract embedding dari crop dengan DeepFace
            try:
                current_embedding = DeepFace.represent(
                    img_path=temp_path,
                    model_name=FACE_MODEL,
                    enforce_detection=True,
                    detector_backend='retinaface'
                )
            except:
                return None

            # Hapus temporary file
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if not current_embedding or len(current_embedding) == 0:
                return None
            
            current_emb = np.array(current_embedding[0]['embedding'])
            # Normalize embedding
            current_emb = current_emb / np.linalg.norm(current_emb) if np.linalg.norm(current_emb) > 0 else current_emb
            
            # ✅ FIXED: Cosine similarity instead of euclidean distance
            max_similarity = -1
            best_match = None

            for name, known_emb in zip(self.known_face_names, self.known_face_encodings):
                # Normalize known embedding
                known_normalized = known_emb / np.linalg.norm(known_emb) if np.linalg.norm(known_emb) > 0 else known_emb
                
                # Hitung cosine similarity
                similarity = np.dot(current_emb, known_normalized)

                print(f"   Comparing with {name}, Similarity: {similarity:.3f}")
                
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = name
            
            print(f"   Best match: {best_match}, Similarity: {max_similarity:.3f}")

            threshold = FACE_THRESHOLD if FACE_THRESHOLD < 1 and FACE_THRESHOLD > 0 else 0.8

            # ✅ FIXED: Return nama jika similarity di atas threshold (0.85 = 85% similar)
            if max_similarity > threshold:
                return best_match
            
            return None
            
        except Exception as e:
            print(f"Face recognition error: {e}")
            return None
    
    def is_same_person(self, current_box, previous_box):
        """Cek apakah masih person yang sama dengan multiple criteria"""
        if previous_box is None:
            return False
        
        # 1. Hitung jarak center
        cx1 = (current_box[0] + current_box[2]) / 2
        cy1 = (current_box[1] + current_box[3]) / 2
        cx2 = (previous_box[0] + previous_box[2]) / 2
        cy2 = (previous_box[1] + previous_box[3]) / 2
        
        center_distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
        
        # 2. Hitung perubahan ukuran (area)
        current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        previous_area = (previous_box[2] - previous_box[0]) * (previous_box[3] - previous_box[1])
        
        if previous_area > 0:
            size_ratio = current_area / previous_area
            size_change = abs(1.0 - size_ratio)
        else:
            size_change = 1.0
        
        # 3. Adaptive threshold berdasarkan ukuran box
        current_width = current_box[2] - current_box[0]
        current_height = current_box[3] - current_box[1]
        box_size = np.sqrt(current_width * current_height)
        
        adaptive_distance_threshold = max(100, box_size * 0.8)
        
        # 4. Decision logic
        distance_ok = center_distance < adaptive_distance_threshold
        size_ok = size_change < PERSON_SIZE_THRESHOLD
        
        return distance_ok and size_ok
    
    def update_tracking(self, person_box, person_name):
        """Update tracking information"""
        self.tracked_person = {
            'box': person_box,
            'name': person_name,
            'last_frame': self.frame_count,
            'size': (person_box[2] - person_box[0]) * (person_box[3] - person_box[1]),
            'center': ((person_box[0] + person_box[2]) / 2, (person_box[1] + person_box[3]) / 2)
        }

    def reset_tracking(self):
        """Reset tracking information"""
        self.tracked_person = {
            'box': None,
            'name': None,
            'last_frame': 0,
            'size': None,
            'center': None
        }
    
    def log_attendance(self, name):
        """✅ UBAH: Log attendance dengan duplicate check"""
        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        time_now = datetime.now().strftime("%H:%M:%S")
        
        # ✅ TAMBAH: Check duplicate attendance
        key = f"{name}_{today}"
        if key in self.today_attendees:
            print(f"⚠️ {name} sudah presensi hari ini (local check)")
            return False  # Sudah absen hari ini (local tracking)
        
        # ✅ TAMBAH: Check database untuk duplicate
        if database_ready:
            from database import check_attendance_exists_today
            try:
                if check_attendance_exists_today(name):
                    print(f"⚠️ {name} sudah presensi hari ini (database check)")
                    # Update local tracking untuk konsistensi
                    self.today_attendees.add(key)
                    
                    # Show notification tapi jangan log ulang
                    self.attendance_display = {
                        'name': f"{name} (SUDAH PRESENSI)",
                        'start_time': time.time(),
                        'duration': ATTENDANCE_DISPLAY_SECONDS
                    }
                    return False
            except Exception as e:
                print(f"❌ Error checking duplicate attendance: {e}")
        
        # ✅ PRIORITAS 1: Coba simpan ke database
        success = False
        if database_ready:
            try:
                from database import log_attendance_by_name
                attendance = log_attendance_by_name(name)
                if attendance:
                    print(f"✅ Database attendance logged: {name} at {time_now}")
                    success = True
                else:
                    print(f"❌ Database logging failed for {name}")
            except Exception as e:
                print(f"❌ Database error: {e}")
        
        # ✅ FALLBACK: Simpan ke CSV jika database gagal
        if not success:
            try:
                # Check CSV untuk duplicate (fallback mode)
                csv_path = Path(CSV_FILE)
                
                # Check existing CSV data
                if csv_path.exists():
                    import pandas as pd
                    df = pd.read_csv(csv_path)
                    today_csv_records = df[(df['Name'] == name) & (df['Date'] == today)]
                    
                    if not today_csv_records.empty:
                        print(f"⚠️ {name} sudah presensi hari ini (CSV check)")
                        self.today_attendees.add(key)
                        
                        # Show notification
                        self.attendance_display = {
                            'name': f"{name} (SUDAH PRESENSI)",
                            'start_time': time.time(),
                            'duration': ATTENDANCE_DISPLAY_SECONDS
                        }
                        return False
                
                # Setup CSV file jika belum ada
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                
                if not csv_path.exists():
                    with open(csv_path, 'w') as f:
                        f.write("Name,Date,Time\n")
                
                # Tulis ke CSV
                with open(CSV_FILE, 'a') as f:
                    f.write(f"{name},{today},{time_now}\n")
                
                print(f"✅ CSV fallback logged: {name} at {time_now}")
                success = True
                
            except Exception as e:
                print(f"❌ CSV fallback error: {e}")
        
        # Update tracking jika berhasil
        if success:
            self.today_attendees.add(key)
            
            # Set attendance display
            self.attendance_display = {
                'name': name,
                'start_time': time.time(),
                'duration': ATTENDANCE_DISPLAY_SECONDS
            }
            
            return True
        
        return False
    
    def update_fps(self):
        """Update FPS counter"""
        self.fps_counter['frames'] += 1
        current_time = time.time()
        elapsed = current_time - self.fps_counter['start_time']
        
        # Update FPS setiap 1 detik
        if elapsed >= 1.0:
            self.fps_counter['current_fps'] = self.fps_counter['frames'] / elapsed
            self.fps_counter['frames'] = 0
            self.fps_counter['start_time'] = current_time
    
    def draw_results(self, frame, persons, helmets, vests, person_name=None, ppe_complete=False):
        """Gambar bounding box dan status di frame"""
        
        # Update FPS
        self.update_fps()
        
        # Gambar detection boxes
        for person in persons:
            x1, y1, x2, y2 = person['box']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Kuning
            cv2.putText(frame, f"Person {person['conf']:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        for helmet in helmets:
            x1, y1, x2, y2 = helmet['box']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Hijau
            cv2.putText(frame, f"Helmet {helmet['conf']:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        for vest in vests:
            x1, y1, x2, y2 = vest['box']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Biru
            cv2.putText(frame, f"Vest {vest['conf']:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Status text
        has_person = len(persons) > 0
        
        if has_person:
            cv2.putText(frame, "PERSON: DETECTED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            if ppe_complete:
                cv2.putText(frame, "PPE: COMPLETE", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "PPE: INCOMPLETE", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "PERSON: NOT DETECTED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Face recognition result
        if person_name:
            cv2.putText(frame, f"FACE: {person_name}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Attendance message
        if self.attendance_display['name'] is not None:
            current_time = time.time()
            elapsed = current_time - self.attendance_display['start_time']
            
            if elapsed < self.attendance_display['duration']:
                remaining = self.attendance_display['duration'] - elapsed
                attendance_text = f"ATTENDANCE: {self.attendance_display['name']} LOGGED"
                timer_text = f"({remaining:.1f}s)"
                
                # Background untuk attendance message
                cv2.rectangle(frame, (10, 120), (600, 180), (0, 150, 0), -1)
                cv2.rectangle(frame, (10, 120), (600, 180), (0, 255, 0), 2)
                
                cv2.putText(frame, attendance_text, (20, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, timer_text, (20, 170), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                self.attendance_display['name'] = None
        
        # FPS dan frame counter
        fps_text = f"FPS: {self.fps_counter['current_fps']:.1f}"
        cv2.putText(frame, fps_text, (frame.shape[1]-120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def process_video(self):
        """Main loop untuk process video"""
        cap = cv2.VideoCapture(VIDEO_PATH)
        
        if not cap.isOpened():
            print("❌ Cannot open video!")
            return
        
        print("🚀 Starting HSE monitoring...")
        frame_time = 1.0 / TARGET_FPS
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            self.frame_count += 1
            
            # 1. Deteksi objects dengan YOLO
            persons, helmets, vests = self.detect_objects(frame)
            
            # 2. Process jika ada person
            person_name = None
            ppe_complete = False
            
            if persons:
                # Ambil person pertama
                main_person = persons[0]
                person_box = main_person['box']
                
                # Cek PPE lengkap
                ppe_complete = self.check_ppe_complete(person_box, helmets, vests)
                
                # Tracking logic
                is_same = self.is_same_person(person_box, self.tracked_person['box'])
                frames_since_last = self.frame_count - self.tracked_person['last_frame']
                
                should_recognize = False
                
                # Logic untuk face recognition
                if self.tracked_person['box'] is None:
                    should_recognize = True
                    print(f"[Frame {self.frame_count}] 🆕 First person detected")
                elif not is_same:
                    should_recognize = True
                    print(f"[Frame {self.frame_count}] 🔄 New person detected (tracking failed)")
                elif frames_since_last > COOLDOWN_FRAMES:
                    should_recognize = True
                    print(f"[Frame {self.frame_count}] ⏰ Cooldown expired ({frames_since_last} frames)")
                else:
                    # Gunakan hasil sebelumnya
                    person_name = self.tracked_person['name']
                    # Update box position untuk tracking
                    self.update_tracking(person_box, person_name)
                    
                    # Debug info
                    if self.frame_count % 30 == 0:
                        print(f"[Frame {self.frame_count}] ✅ Same person tracked: {person_name} ({frames_since_last} frames)")
                
                # Face recognition hanya jika PPE complete DAN perlu recognize
                if should_recognize and ppe_complete:
                    print("   🔍 Performing face recognition...")
                    person_name = self.recognize_face(frame, person_box)
                    
                    # Update tracker
                    self.update_tracking(person_box, person_name)
                    
                    # Log attendance
                    if person_name:
                        self.log_attendance(person_name)
                    else:
                        print("   ❌ Face not recognized")
                
                elif should_recognize and not ppe_complete:
                    print("   ⚠️ New person detected but PPE incomplete - skipping face recognition")
                    self.update_tracking(person_box, None)
                
                elif not ppe_complete and person_name:
                    print(f"   ⚠️ Same person ({person_name}) but PPE incomplete")
                    self.update_tracking(person_box, person_name)
                
            else:
                # Reset tracker jika tidak ada person
                if self.tracked_person['box'] is not None:
                    print(f"[Frame {self.frame_count}] 👤 No person detected - reset tracking")
                self.reset_tracking()
            
            # 4. Gambar hasil di frame
            frame = self.draw_results(frame, persons, helmets, vests, person_name, ppe_complete)
            
            # 5. Show frame
            cv2.imshow('HSE Monitoring System', frame)
            
            # 6. FPS control
            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
            
            # Exit dengan 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("🏁 HSE monitoring finished")
        