import streamlit as st
import cv2
import numpy as np
from hse import SimpleHSE
from deepface import DeepFace
from config import *
import os
from pathlib import Path
import pandas as pd
import time

# Import database functions
from database import (
    get_attendance_today,
    get_all_employees,
    database_ready,
    get_database_info,
    test_database_connection
)

# ===== KONFIGURASI HALAMAN =====
st.set_page_config(
    page_title="HSE Monitoring System",
    page_icon="🦺",
    layout="wide"
)

# ===== STYLE CSS SEDERHANA =====
st.markdown("""
<style>
.big-font {
    font-size:24px !important;
    font-weight: bold;
}
.success-box {
    padding: 10px;
    border-radius: 5px;
    background-color: #d4edda;
    border: 1px solid #c3e6cb;
    color: #155724;
}
.warning-box {
    padding: 10px;
    border-radius: 5px;
    background-color: #fff3cd;
    border: 1px solid #ffeaa7;
    color: #856404;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
}
.stTabs [data-baseweb="tab"] {
    height: 50px;
    white-space: pre-wrap;
    background-color: #F0F2F6;
    border-radius: 4px 4px 0px 0px;
    gap: 1px;
    padding-top: 10px;
    padding-bottom: 10px;
    color: #000000 !important;
}
.stTabs [aria-selected="true"] {
    background-color: #FFFFFF;
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)

# ===== SIDEBAR: DATABASE STATUS =====
with st.sidebar:
    st.header("🗃️ Database Status")
    
    if database_ready:
        st.success("✅ Database Connected")
        
        # Test connection button
        if st.button("🔍 Test Connection"):
            success, message = test_database_connection()
            if success:
                st.success(message)
            else:
                st.error(message)
        
        # Show database info
        if st.button("📋 Database Info"):
            info = get_database_info()
            st.json(info)
    else:
        st.error("❌ Database Offline")
        st.warning("System akan menggunakan CSV backup")
        
        # Show database info untuk debugging
        if st.button("🔧 Debug Info"):  
            info = get_database_info()
            st.json(info)

# ===== HEADER =====
st.title("🦺 HSE Monitoring System")
st.markdown("**Sistem Keselamatan Kerja dengan AI**")
st.markdown("---")

# ===== TABS NAVIGATION =====
tab1, tab2 = st.tabs(["📹 Live Monitoring", "📸 Tambah Wajah"])

# ===== TAB 1: LIVE MONITORING =====
with tab1:
    # Main content untuk live monitoring
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📺 Live Camera")
        camera_placeholder = st.empty()
        
        # Status boxes
        status_col1, status_col2, status_col3 = st.columns(3)
        
        with status_col1:
            person_status = st.empty()
        
        with status_col2:
            ppe_status = st.empty()
            
        with status_col3:
            face_status = st.empty()
    
    with col2:
        st.header("📊 Status & Data")
        
        # ✅ UBAH: Employee list dari database + fallback ke folder
        st.subheader("👥 Employee List")
        if database_ready:
            try:
                employees = get_all_employees()
                if employees:
                    st.write(f"📊 Total: {len(employees)} employees")
                    
                    # ✅ TAMBAH: Import function untuk last attendance
                    from database import get_employee_last_attendance, check_attendance_exists_today
                    
                    for emp in employees:
                        has_face = "✅" if emp.face_embedding else "❌"
                        
                        # ✅ TAMBAH: Check attendance status hari ini
                        try:
                            already_attended_today = check_attendance_exists_today(emp.name)
                            attendance_status = "🟢" if already_attended_today else "⚪"
                            
                            # Get last attendance
                            last_attendance = get_employee_last_attendance(emp.name)
                            if last_attendance:
                                last_time = last_attendance.timestamp.strftime("%m/%d %H:%M")
                                st.text(f"{has_face} {attendance_status} {emp.name} (ID: {emp.id}) - Last: {last_time}")
                            else:
                                st.text(f"{has_face} {attendance_status} {emp.name} (ID: {emp.id}) - No attendance")
                                
                        except Exception as e:
                            st.text(f"{has_face} {emp.name} (ID: {emp.id}) - Status: Error")
                else:
                    st.info("Belum ada employee di database")
            except Exception as e:
                st.error(f"Error loading employees: {e}")
                
                # Fallback ke folder known_faces
                st.caption("📁 Fallback - dari folder:")
                known_faces_dir = Path("known_faces")
                if known_faces_dir.exists():
                    face_files = list(known_faces_dir.glob("*.jpg"))
                    if face_files:
                        for face_file in face_files:
                            st.text(f"👤 {face_file.stem}")
                    else:
                        st.info("Belum ada wajah tersimpan")
        else:
            # Database offline - show dari folder
            st.caption("🔄 Dari folder (database offline):")
            known_faces_dir = Path("known_faces")
            if known_faces_dir.exists():
                face_files = list(known_faces_dir.glob("*.jpg"))
                if face_files:
                    for face_file in face_files:
                        st.text(f"👤 {face_file.stem}")
                else:
                    st.info("Belum ada wajah tersimpan")
        
        # ✅ UBAH: Data presensi dari database + fallback ke CSV
        st.subheader("📊 Presensi Hari Ini")
        if database_ready:
            try:
                attendance_records = get_attendance_today()
                if attendance_records:
                    # Convert ke format dataframe
                    data = []
                    for record in attendance_records:
                        data.append({
                            "Name": record.employee.name,
                            "Time": record.timestamp.strftime("%H:%M:%S"),
                            "Date": record.timestamp.strftime("%Y-%m-%d")
                        })
                    
                    df = pd.DataFrame(data)
                    st.dataframe(df[['Name', 'Time']], use_container_width=True)
                    st.caption(f"📊 Total presensi: {len(attendance_records)}")
                else:
                    st.info("Belum ada presensi hari ini")
            except Exception as e:
                st.error(f"Error loading attendance: {e}")
                
                # Fallback ke CSV
                st.caption("📁 Fallback - dari CSV:")
                csv_file = Path("logs/attendance.csv")
                if csv_file.exists():
                    try:
                        df = pd.read_csv(csv_file)
                        today = pd.Timestamp.now().strftime("%Y-%m-%d")
                        today_data = df[df['Date'] == today]
                        
                        if not today_data.empty:
                            st.dataframe(today_data[['Name', 'Time']], use_container_width=True)
                        else:
                            st.info("Belum ada presensi hari ini")
                    except Exception as e:
                        st.info("Belum ada data presensi")
                else:
                    st.info("Belum ada data presensi")
        else:
            # Database offline - show dari CSV
            st.caption("🔄 Dari CSV (database offline):")
            csv_file = Path("logs/attendance.csv")
            if csv_file.exists():
                try:
                    df = pd.read_csv(csv_file)
                    today = pd.Timestamp.now().strftime("%Y-%m-%d")
                    today_data = df[df['Date'] == today]
                    
                    if not today_data.empty:
                        st.dataframe(today_data[['Name', 'Time']], use_container_width=True)
                    else:
                        st.info("Belum ada presensi hari ini")
                except Exception as e:
                    st.info("Belum ada data presensi")
            else:
                st.info("Belum ada data presensi")
    
    # Tombol kontrol
    st.markdown("---")
    control_col1, control_col2 = st.columns([1, 1])
    
    with control_col1:
        start_live = st.button("▶️ Mulai Live Monitoring", type="primary", key="start_live")
    
    with control_col2:
        stop_live = st.button("⏹️ Stop Live", type="secondary", key="stop_live")
    
    # ✅ OPTIMIZED: Initialize session state with performance variables
    if 'monitoring_active' not in st.session_state:
        st.session_state.monitoring_active = False
    if 'hse_system' not in st.session_state:
        st.session_state.hse_system = None
    if 'frame_count' not in st.session_state:
        st.session_state.frame_count = 0
    if 'detection_interval' not in st.session_state:
        st.session_state.detection_interval = 2
    if 'last_detections' not in st.session_state:
        st.session_state.last_detections = ([], [], [])
    
    # Start monitoring
    if start_live:
        st.session_state.monitoring_active = True
        if st.session_state.hse_system is None:
            with st.spinner("Loading AI models..."):
                st.session_state.hse_system = SimpleHSE()
    
    # Stop monitoring
    if stop_live:
        st.session_state.monitoring_active = False
        if 'camera' in st.session_state:
            st.session_state.camera.release()
            del st.session_state.camera
    
    # ✅ OPTIMIZED: Live camera processing with FPS control
    if st.session_state.monitoring_active:
        frame_delay = 1.0 / TARGET_FPS  # Calculate delay from FPS

        live_container = st.container()
        
        with live_container:
            if 'camera' not in st.session_state:
                st.session_state.camera = cv2.VideoCapture(0)
                # ✅ OPTIMIZED: Set camera properties from config
                st.session_state.camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                st.session_state.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                st.session_state.camera.set(cv2.CAP_PROP_FPS, TARGET_FPS)
                st.session_state.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
                
                if not st.session_state.camera.isOpened():
                    st.error("❌ Tidak bisa mengakses kamera!")
                    st.session_state.monitoring_active = False
                else:
                    st.success("✅ Kamera berhasil diakses!")
            
            if 'camera' in st.session_state:
                for _ in range(100):
                    if not st.session_state.monitoring_active:
                        break
                        
                    ret, frame = st.session_state.camera.read()
                    
                    if ret:
                        hse = st.session_state.hse_system
                        # ✅ OPTIMIZED: Use config frame size
                        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                        
                        # ✅ OPTIMIZED: Smart detection - every N frames
                        if st.session_state.frame_count % st.session_state.detection_interval == 0:
                            persons, helmets, vests = hse.detect_objects(frame)
                            # Cache results
                            st.session_state.last_detections = (persons, helmets, vests)
                        else:
                            # Use cached results
                            persons, helmets, vests = st.session_state.last_detections
                        
                        person_detected = len(persons) > 0
                        ppe_complete = False
                        person_name = None
                        
                        if person_detected:
                            main_person = persons[0]
                            person_box = main_person['box']
                            ppe_complete = hse.check_ppe_complete(person_box, helmets, vests)
                            
                            # ✅ SMART TRACKING LOGIC (unchanged)
                            # Initialize tracking variables if not exist
                            if not hasattr(st.session_state, 'tracked_box'):
                                st.session_state.tracked_box = None
                            if not hasattr(st.session_state, 'tracked_name'):
                                st.session_state.tracked_name = None
                            if not hasattr(st.session_state, 'last_recognition_frame'):
                                st.session_state.last_recognition_frame = 0
                            
                            # Check if same person
                            is_same = False
                            if st.session_state.tracked_box is not None:
                                is_same = hse.is_same_person(person_box, st.session_state.tracked_box)
                            
                            frames_since_last = st.session_state.frame_count - st.session_state.last_recognition_frame
                            should_recognize = False
                            person_name = None
                            
                            # ✅ DECISION LOGIC
                            if st.session_state.tracked_box is None:
                                should_recognize = True
                                print(f"[Frame {st.session_state.frame_count}] 🆕 First person detected")
                            elif not is_same:
                                should_recognize = True
                                print(f"[Frame {st.session_state.frame_count}] 🔄 New person detected")
                            elif frames_since_last > COOLDOWN_FRAMES:  
                                should_recognize = True
                                print(f"[Frame {st.session_state.frame_count}] ⏰ Cooldown expired ({frames_since_last} frames)")
                            else:
                                # Use previous result
                                person_name = st.session_state.tracked_name
                                if st.session_state.frame_count % 30 == 0:
                                    print(f"[Frame {st.session_state.frame_count}] ✅ Same person tracked: {person_name}")
                            
                            # ✅ FACE RECOGNITION
                            if should_recognize and ppe_complete:
                                print("   🔍 Performing face recognition...")
                                person_name = hse.recognize_face(frame, person_box)
                                
                                # Update tracking
                                st.session_state.tracked_box = person_box
                                st.session_state.tracked_name = person_name
                                st.session_state.last_recognition_frame = st.session_state.frame_count
                                
                                # Log attendance
                                if person_name:
                                    success = hse.log_attendance(person_name)
                                    
                                    if success and database_ready:
                                        st.toast(f"✅ {person_name} attendance logged to database!", icon="✅")
                                    elif success:
                                        st.toast(f"✅ {person_name} attendance logged to CSV!", icon="📁")
                                    elif database_ready:
                                        # Check alasan kenapa gagal
                                        from database import check_attendance_exists_today
                                        if not check_attendance_exists_today(person_name):
                                            st.toast(f"❌ Error logging attendance for {person_name}", icon="❌")
                                    else:
                                        # Fallback mode - kemungkinan duplicate di CSV
                                        st.toast(f"⚠️ {person_name} mungkin sudah presensi hari ini!", icon="⚠️")
                                else:
                                    print("   ❌ Face not recognized")
                            
                            elif should_recognize and not ppe_complete:
                                print("   ⚠️ New person detected but PPE incomplete - skipping face recognition")
                                # Update tracking tanpa nama
                                st.session_state.tracked_box = person_box
                                st.session_state.tracked_name = None
                                st.session_state.last_recognition_frame = st.session_state.frame_count
                            
                            elif not ppe_complete and person_name:
                                print(f"   ⚠️ Same person ({person_name}) but PPE incomplete")
                                # Update box position untuk tracking
                                st.session_state.tracked_box = person_box

                        else:
                            # ✅ CLEAR TRACKING when no person
                            st.session_state.tracked_box = None
                            st.session_state.tracked_name = None

                        st.session_state.frame_count += 1

                        # Status updates
                        if person_detected:
                            person_status.markdown('<div class="success-box">✅ PERSON DETECTED</div>', unsafe_allow_html=True)
                        else:
                            person_status.markdown('<div class="warning-box">❌ NO PERSON</div>', unsafe_allow_html=True)

                        if ppe_complete:
                            ppe_status.markdown('<div class="success-box">✅ PPE COMPLETE</div>', unsafe_allow_html=True)
                        else:
                            ppe_status.markdown('<div class="warning-box">❌ PPE INCOMPLETE</div>', unsafe_allow_html=True)

                        if person_name:
                            face_status.markdown(f'<div class="success-box">👤 {person_name}</div>', unsafe_allow_html=True)
                        else:
                            face_status.markdown('<div class="warning-box">❓ UNKNOWN</div>', unsafe_allow_html=True)

                        frame = hse.draw_results(frame, persons, helmets, vests, person_name, ppe_complete)
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        camera_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                        # ✅ OPTIMIZED: FPS-controlled delay
                        time.sleep(max(0.01, frame_delay - 0.03))  # Adjust for processing time
                    
                    else:
                        break
                
                # ✅ OPTIMIZED: Smart rerun - every 2 frames for UI responsiveness
                if st.session_state.monitoring_active and st.session_state.frame_count % 2 == 0:
                    st.rerun()

# ===== TAB 2: TAMBAH WAJAH =====
with tab2:
    st.header("📸 Tambah Wajah Baru")
    st.markdown("**Langkah mudah untuk menambah wajah:**")
    st.markdown("1️⃣ Pilih employee atau tambah baru")
    st.markdown("2️⃣ Nyalakan kamera")
    st.markdown("3️⃣ Posisikan wajah di kotak hijau")
    st.markdown("4️⃣ Tekan tombol 'Ambil Foto' dan simpan")
    
    # ✅ DATABASE STATUS INFO
    if database_ready:
        st.info("✅ Employee akan otomatis ditambahkan ke database")
    else:
        st.warning("⚠️ Database offline - hanya akan menyimpan foto ke folder")
    
    # ✅ EMPLOYEE SELECTION SECTION
    st.markdown("---")
    employee_col1, employee_col2 = st.columns([1, 1])
    
    with employee_col1:
        st.subheader("👥 Pilih Employee")
        
        # Load existing employees
        existing_employees = []
        if database_ready:
            try:
                from database import get_all_employees
                employees = get_all_employees()
                existing_employees = [(f"{emp.name} (ID: {emp.id})", emp.id, emp.name) for emp in employees]
            except Exception as e:
                st.error(f"Error loading employees: {e}")
        
        # Employee selection dropdown
        employee_options = ["-- Tambah Employee Baru --"] + [emp[0] for emp in existing_employees]
        selected_option = st.selectbox(
            "Pilih Employee yang ada atau buat baru:",
            employee_options,
            key="employee_selector"
        )
        
        # Determine selected employee
        selected_employee_id = None
        selected_employee_name = None
        
        if selected_option != "-- Tambah Employee Baru --":
            # Find selected employee data
            for emp_display, emp_id, emp_name in existing_employees:
                if emp_display == selected_option:
                    selected_employee_id = emp_id
                    selected_employee_name = emp_name
                    break
            
            st.success(f"✅ Dipilih: {selected_employee_name} (ID: {selected_employee_id})")
            
            # Show existing face info
            if database_ready:
                try:
                    from database import get_employee_last_attendance
                    last_attendance = get_employee_last_attendance(selected_employee_name)
                    if last_attendance:
                        st.info(f"📊 Last attendance: {last_attendance.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
                    else:
                        st.info("📊 Belum pernah presensi")
                    
                    # Check if has face embedding
                    for emp_display, emp_id, emp_name in existing_employees:
                        if emp_id == selected_employee_id:
                            # Get employee object
                            employee_obj = next((emp for emp in employees if emp.id == emp_id), None)
                            if employee_obj and employee_obj.face_embedding:
                                st.warning("⚠️ Employee ini sudah punya face embedding. Foto baru akan mengganti yang lama.")
                            else:
                                st.info("✅ Employee belum punya face embedding.")
                            break
                except Exception as e:
                    st.error(f"Error checking employee info: {e}")
    
    with employee_col2:
        st.subheader("➕ Tambah Employee Baru")
        
        new_employee_name = st.text_input(
            "Nama Employee Baru:", 
            placeholder="Contoh: john_doe",
            key="new_employee_input",
            disabled=(selected_option != "-- Tambah Employee Baru --")
        )
        
        if selected_option == "-- Tambah Employee Baru --" and new_employee_name:
            # Check if name already exists
            name_exists = False
            if database_ready:
                for emp_display, emp_id, emp_name in existing_employees:
                    if emp_name.lower() == new_employee_name.lower():
                        name_exists = True
                        st.error(f"❌ Nama '{new_employee_name}' sudah ada! Pilih dari dropdown atau gunakan nama lain.")
                        break
            
            if not name_exists:
                st.success(f"✅ Siap membuat employee baru: {new_employee_name}")
                selected_employee_name = new_employee_name
                selected_employee_id = None  # Will be created later
        
        elif selected_option == "-- Tambah Employee Baru --":
            st.info("💡 Masukkan nama untuk employee baru")
    
    # Determine final employee info
    final_employee_name = selected_employee_name or new_employee_name
    
    # ✅ CAMERA SECTION (sama seperti sebelumnya tapi dengan employee info)
    st.markdown("---")
    
    # Initialize session state untuk camera capture
    if 'capture_active' not in st.session_state:
        st.session_state.capture_active = False
    if 'captured_image' not in st.session_state:
        st.session_state.captured_image = None
    if 'capture_requested' not in st.session_state:
        st.session_state.capture_requested = False
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📷 Kamera")
        
        # Show current target
        if final_employee_name:
            if selected_employee_id:
                st.info(f"🎯 Target: {final_employee_name} (ID: {selected_employee_id}) - Update Face")
            else:
                st.info(f"🎯 Target: {final_employee_name} - New Employee")
        else:
            st.warning("⚠️ Pilih atau buat employee terlebih dahulu!")
        
        capture_placeholder = st.empty()
        
        # Tombol kontrol kamera
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        
        with btn_col1:
            start_camera = st.button(
                "📹 Nyalakan Kamera", 
                key="start_camera",
                disabled=(not final_employee_name)
            )
        
        with btn_col2:
            if st.button(
                "📸 Ambil Foto", 
                key="capture_photo",
                disabled=(not final_employee_name)
            ):
                st.session_state.capture_requested = True
        
        with btn_col3:
            stop_camera = st.button("⏹️ Matikan Kamera", key="stop_camera")
    
    with col2:
        st.subheader("💾 Simpan Wajah")
        
        # Show target info
        if final_employee_name:
            st.markdown(f"**Target Employee:** {final_employee_name}")
            if selected_employee_id:
                st.markdown(f"**ID:** {selected_employee_id}")
                st.markdown("**Mode:** Update Existing")
            else:
                st.markdown("**Mode:** Create New")
        
        # Show captured image
        if st.session_state.captured_image is not None:
            captured_rgb = cv2.cvtColor(st.session_state.captured_image, cv2.COLOR_BGR2RGB)
            st.image(captured_rgb, caption="Foto yang diambil", width=200)
            
            if st.button("💾 Simpan Wajah", key="save_face") and final_employee_name:
                try:
                    # Buat folder known_faces
                    known_faces_dir = Path("known_faces")
                    known_faces_dir.mkdir(exist_ok=True)
                    
                    # Simpan foto ke folder
                    file_path = known_faces_dir / f"{final_employee_name}.jpg"
                    cv2.imwrite(str(file_path), st.session_state.captured_image)
                    
                    # ✅ DATABASE OPERATIONS
                    if database_ready:
                        try:
                            # ✅ FIXED: Import functions yang benar
                            from database import get_or_create_employee, update_employee_face_embedding
                            
                            # ✅ USE CONFIG: Generate face embedding dengan model dari config
                            embedding = DeepFace.represent(
                                img_path=str(file_path),
                                model_name=FACE_MODEL,
                                enforce_detection=False
                            )
                            
                            if selected_employee_id:
                                # ✅ UPDATE EXISTING EMPLOYEE
                                success = update_employee_face_embedding(selected_employee_id, embedding)
                                if success:
                                    st.success(f"✅ Face embedding updated for {final_employee_name} (ID: {selected_employee_id})!")
                                else:
                                    st.error(f"❌ Failed to update face embedding for {final_employee_name}")
                            else:
                                # ✅ CREATE NEW EMPLOYEE
                                employee = get_or_create_employee(final_employee_name, embedding)
                                if employee:
                                    st.success(f"✅ Employee {final_employee_name} berhasil ditambahkan ke database! (ID: {employee.id})")
                                    
                                    # Update our tracking
                                    selected_employee_id = employee.id
                                else:
                                    st.warning(f"⚠️ Foto tersimpan tapi gagal menambahkan ke database")
                                    
                        except Exception as db_error:
                            st.warning(f"⚠️ Foto tersimpan tapi database error: {db_error}")
                            st.error(f"Detail: {str(db_error)}")
                    else:
                        st.info(f"✅ Foto {final_employee_name} tersimpan (database offline)")
                    
                    # ✅ RELOAD KNOWN FACES in HSE system
                    if 'hse_system' in st.session_state and st.session_state.hse_system:
                        try:
                            st.session_state.hse_system.load_known_faces()
                            st.info("🔄 Face recognition system reloaded")
                        except Exception as reload_error:
                            st.warning(f"⚠️ Face system reload error: {reload_error}")
                    
                    # Clear captured image and refresh
                    st.session_state.captured_image = None
                    time.sleep(1)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error menyimpan foto: {str(e)}")
            
            elif st.button("🗑️ Hapus Foto", key="delete_photo"):
                st.session_state.captured_image = None
                st.rerun()
        
        else:
            if final_employee_name:
                st.info("📸 Ambil foto untuk melanjutkan")
            else:
                st.info("📸 Pilih employee terlebih dahulu")
    
    # ✅ OPTIMIZED: Camera processing with FPS control
    # Camera control logic
    if start_camera:
        st.session_state.capture_active = True
    
    if stop_camera:
        st.session_state.capture_active = False
        if 'capture_camera' in st.session_state:
            st.session_state.capture_camera.release()
            del st.session_state.capture_camera
    
    # Camera capture processing
    if st.session_state.capture_active:
        # Use FPS control from sidebar
        frame_delay = 1.0 / TARGET_FPS
        
        capture_container = st.container()
        
        with capture_container:
            if 'capture_camera' not in st.session_state:
                st.session_state.capture_camera = cv2.VideoCapture(0)
                # ✅ USE CONFIG: Set camera properties
                st.session_state.capture_camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                st.session_state.capture_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                st.session_state.capture_camera.set(cv2.CAP_PROP_FPS, TARGET_FPS)
                
                if not st.session_state.capture_camera.isOpened():
                    st.error("❌ Tidak bisa mengakses kamera!")
                    st.session_state.capture_active = False
            
            if 'capture_camera' in st.session_state:
                for _ in range(50):
                    if not st.session_state.capture_active:
                        break
                        
                    ret, frame = st.session_state.capture_camera.read()
                    
                    if ret:
                        # ✅ USE CONFIG: Resize menggunakan config frame size
                        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                        
                        # Add guide overlay
                        height, width = frame.shape[:2]
                        center_x, center_y = width // 2, height // 2
                        box_size = 200
                        
                        cv2.rectangle(
                            frame, 
                            (center_x - box_size//2, center_y - box_size//2),
                            (center_x + box_size//2, center_y + box_size//2),
                            (0, 255, 0), 3
                        )
                        
                        # ✅ ENHANCED: Show target name in overlay
                        if final_employee_name:
                            cv2.putText(frame, f"Target: {final_employee_name}", (50, 30), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        cv2.putText(frame, "Posisikan wajah di kotak hijau", (50, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        if st.session_state.capture_requested:
                            crop_x1 = max(0, center_x - box_size//2)
                            crop_y1 = max(0, center_y - box_size//2)
                            crop_x2 = min(width, center_x + box_size//2)
                            crop_y2 = min(height, center_y + box_size//2)
                            
                            cropped_face = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                            
                            if cropped_face.size > 0:
                                cropped_face = cv2.resize(cropped_face, (300, 300))
                                st.session_state.captured_image = cropped_face.copy()
                                st.success("📸 Foto wajah berhasil diambil!")
                            else:
                                st.error("❌ Gagal mengambil foto!")
                            
                            st.session_state.capture_requested = False
                        
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        capture_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                        
                        # ✅ OPTIMIZED: Use FPS control for face capture
                        time.sleep(max(0.01, frame_delay))
                    
                    else:
                        break
                
                if st.session_state.capture_active:
                    st.rerun()

# ===== FOOTER =====
st.markdown("---")
footer_col1, footer_col2 = st.columns(2)

with footer_col1:
    st.markdown("**HSE Monitoring System** - Powered by YOLO & DeepFace")

with footer_col2:
    if database_ready:
        st.markdown("🗃️ **Database:** Connected")
    else:
        st.markdown("🗃️ **Database:** Offline (CSV mode)")