import os
from dotenv import load_dotenv

# Load environment variables dari .env file
load_dotenv()

# ===== KONFIGURASI GLOBAL (BISA DIUBAH SESUAI KEBUTUHAN) =====
MODEL_PATH = 'models/hse_model.pt'  # Path model YOLO
VIDEO_PATH = 'media/1.mp4'                          # Path video input
KNOWN_FACES_DIR = './known_faces'                   # Folder foto wajah yang dikenal
CSV_FILE = 'logs/attendance.csv'                    # File presensi

# Pengaturan deteksi
CONFIDENCE_THRESHOLD = 0.3          # Confidence minimum untuk deteksi YOLO (0.0-1.0)
OVERLAP_THRESHOLD = 0.3             # Minimum overlap PPE dengan person (0.0-1.0)
FACE_MODEL = 'ArcFace'              # Model face recognition: Facenet, ArcFace, VGG-Face
FACE_THRESHOLD = 0.4                # Threshold face recognition (makin besar makin strict (maks=1))

# Pengaturan tracking person
PERSON_DISTANCE_THRESHOLD = 200     # Jarak maksimal untuk dianggap person yang sama (pixel)
PERSON_SIZE_THRESHOLD = 0.7         # Perubahan maksimal ukuran person (30%)
COOLDOWN_FRAMES = 600               # Cooldown sebelum re-recognize face (frame)

# Pengaturan tampilan
ATTENDANCE_DISPLAY_SECONDS = 5      # Berapa detik tampilkan attendance di layar
TARGET_FPS = 10                     # Target FPS untuk processing
FRAME_WIDTH = 1280                  # Lebar frame
FRAME_HEIGHT = 720                  # Tinggi frame

# ✅ FIX: Database config dari .env dengan fallback
DB_USERNAME = os.getenv('DB_USERNAME', 'root')
DB_PASSWORD = os.getenv('DB_PASSWORD', '')
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = os.getenv('DB_PORT', '3306')
DB_NAME = os.getenv('DB_NAME', 'hse_db')

DATABASE_URL = f"mysql+pymysql://{DB_USERNAME}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"