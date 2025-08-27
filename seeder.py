import json
from datetime import datetime, timedelta
from database import get_attendance_today
import random
from pathlib import Path

# Import database functions
from database import (
    create_employee,
    create_attendance,
    get_all_employees,
    database_ready,
    SessionLocal
)

def seed_sample_employees():
    """Seed database dengan sample employees"""
    print("🌱 Seeding sample employees...")
    
    if not database_ready:
        print("❌ Database tidak ready! Tidak bisa seed data.")
        return False
    
    # Sample employees data
    sample_employees = [
        {"name": "john_doe", "face_embedding": None},
        {"name": "jane_smith", "face_embedding": None},
        {"name": "mike_wilson", "face_embedding": None},
        {"name": "sarah_jones", "face_embedding": None},
        {"name": "david_brown", "face_embedding": None},
    ]
    
    success_count = 0
    
    for emp_data in sample_employees:
        try:
            # Cek apakah employee sudah ada
            existing_employees = get_all_employees()
            existing_names = [emp.name for emp in existing_employees]
            
            if emp_data["name"] not in existing_names:
                employee = create_employee(
                    name=emp_data["name"],
                    face_embedding=emp_data["face_embedding"]
                )
                
                if employee:
                    print(f"   ✅ Created employee: {employee.name} (ID: {employee.id})")
                    success_count += 1
                else:
                    print(f"   ❌ Failed to create employee: {emp_data['name']}")
            else:
                print(f"   ⚠️ Employee already exists: {emp_data['name']}")
                
        except Exception as e:
            print(f"   ❌ Error creating employee {emp_data['name']}: {e}")
    
    print(f"✅ Successfully created {success_count} employees")
    return True

def seed_sample_attendance():
    """Seed database dengan sample attendance data"""
    print("🌱 Seeding sample attendance...")
    
    if not database_ready:
        print("❌ Database tidak ready! Tidak bisa seed data.")
        return False
    
    # Get all employees
    employees = get_all_employees()
    if not employees:
        print("❌ Tidak ada employees di database! Seed employees dulu.")
        return False
    
    success_count = 0
    
    # Generate attendance untuk 3 hari terakhir
    for days_ago in range(3):
        date_offset = datetime.now() - timedelta(days=days_ago)
        
        # Random employees yang absen (50-80% dari total)
        attending_employees = random.sample(
            employees, 
            random.randint(len(employees)//2, int(len(employees)*0.8))
        )
        
        for employee in attending_employees:
            try:
                # Random time dalam jam kerja (08:00 - 17:00)
                random_hour = random.randint(8, 16)
                random_minute = random.randint(0, 59)
                random_second = random.randint(0, 59)
                
                # Set tanggal dan waktu
                attendance_time = date_offset.replace(
                    hour=random_hour,
                    minute=random_minute,
                    second=random_second,
                    microsecond=0
                )
                
                # Manual insert ke database (bypass today check)
                db = SessionLocal()
                try:
                    from database import Attendance
                    attendance = Attendance(
                        employee_id=employee.id,
                        timestamp=attendance_time
                    )
                    db.add(attendance)
                    db.commit()
                    
                    print(f"   ✅ Attendance: {employee.name} at {attendance_time.strftime('%Y-%m-%d %H:%M:%S')}")
                    success_count += 1
                    
                finally:
                    db.close()
                    
            except Exception as e:
                print(f"   ❌ Error creating attendance for {employee.name}: {e}")
    
    print(f"✅ Successfully created {success_count} attendance records")
    return True

def seed_face_embeddings_from_folder():
    """Update face embeddings untuk employees yang ada foto di folder known_faces"""
    print("🌱 Updating face embeddings from known_faces folder...")
    
    if not database_ready:
        print("❌ Database tidak ready!")
        return False
    
    known_faces_dir = Path("known_faces")
    if not known_faces_dir.exists():
        print("❌ Folder known_faces tidak ada!")
        return False
    
    try:
        from deepface import DeepFace
        from config import FACE_MODEL
        import numpy as np
        
        employees = get_all_employees()
        updated_count = 0
        
        for employee in employees:
            # Cari foto dengan nama yang sama
            photo_path = known_faces_dir / f"{employee.name}.jpg"
            
            if photo_path.exists():
                try:
                    print(f"   🔍 Processing {employee.name}...")
                    
                    # Extract face embedding
                    embedding = DeepFace.represent(
                        img_path=str(photo_path),
                        model_name=FACE_MODEL,
                        enforce_detection=False
                    )
                    
                    if embedding and len(embedding) > 0:
                        # ✅ FIXED: Use binary conversion instead of JSON
                        from database import update_employee_face_embedding
                        success = update_employee_face_embedding(employee.id, embedding)
                        
                        if success:
                            print(f"   ✅ Updated face embedding for {employee.name}")
                            updated_count += 1
                        else:
                            print(f"   ❌ Failed to update {employee.name}")
                    else:
                        print(f"   ⚠️ No face detected in {employee.name}.jpg")
                        
                except Exception as e:
                    print(f"   ❌ Error processing {employee.name}: {e}")
            else:
                print(f"   ⚠️ No photo found for {employee.name}")
        
        print(f"✅ Successfully updated {updated_count} face embeddings")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Install required packages: pip install deepface")
        return False


def show_database_summary():
    """Tampilkan summary database setelah seeding"""
    print("\n" + "="*50)
    print("📊 DATABASE SUMMARY")
    print("="*50)
    
    if not database_ready:
        print("❌ Database tidak ready!")
        return
    
    try:
        # Employee count
        employees = get_all_employees()
        print(f"👥 Total Employees: {len(employees)}")
        
        for emp in employees:
            has_face = "✅" if emp.face_embedding else "❌"
            print(f"   {has_face} {emp.name} (ID: {emp.id})")
        
        # Attendance count
        from database import get_all_attendance
        all_attendance = get_all_attendance()
        print(f"\n📊 Total Attendance Records: {len(all_attendance)}")
        
        # Today's attendance
        today_attendance = get_attendance_today()
        print(f"📅 Today's Attendance: {len(today_attendance)}")
        
        if today_attendance:
            for record in today_attendance:
                print(f"   📝 {record.employee.name} - {record.timestamp.strftime('%H:%M:%S')}")
        
        print("\n✅ Database seeding completed successfully!")
        
    except Exception as e:
        print(f"❌ Error getting database summary: {e}")

def main():
    """Main seeder function"""
    print("🌱 HSE DATABASE SEEDER")
    print("="*30)
    
    if not database_ready:
        print("❌ Database tidak ready! Pastikan MySQL berjalan dan config benar.")
        return
    
    print("Pilih opsi seeding:")
    print("1. Seed Sample Employees")
    print("2. Seed Sample Attendance") 
    print("3. Update Face embeddings dari Folder")
    print("4. Create Sample Photos (Placeholder)")
    print("5. Seed All (1+2+3)")
    print("6. Show Database Summary")
    print("0. Exit")
    
    choice = input("\nPilih (0-6): ").strip()
    
    if choice == "1":
        seed_sample_employees()
    elif choice == "2":
        seed_sample_attendance()
    elif choice == "3":
        seed_face_embeddings_from_folder()
    elif choice == "5":
        print("🚀 Running full seed...")
        seed_sample_employees()
        seed_sample_attendance()
        seed_face_embeddings_from_folder()
    elif choice == "6":
        show_database_summary()
    elif choice == "0":
        print("👋 Bye!")
        return
    else:
        print("❌ Pilihan tidak valid!")
        return
    
    # Show summary setelah seeding
    print("\n" + "-"*30)
    show_database_summary()

if __name__ == "__main__":
    main()