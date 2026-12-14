import os
from datetime import datetime, time
from typing import List, Optional
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.52"))
WIB = ZoneInfo("Asia/Jakarta")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY wajib diisi di file .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(
    title="Backend Absensi Sholat Santri - InsightFace & Supabase",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti dengan URL Vercel Anda saat produksi
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model InsightFace sekali saat aplikasi mulai
face_app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1, det_size=(320, 320))

# Format: waktu_sholat: (mulai_absen, batas_tepat_waktu, akhir_absen)
JADWAL_SHOLAT = {
    "Subuh": (time(4, 0), time(4, 50), time(5, 30)),
    "Dzuhur": (time(11, 30), time(12, 15), time(13, 15)),
    "Ashar": (time(14, 45), time(15, 30), time(16, 30)),
    "Maghrib": (time(17, 30), time(18, 10), time(19, 0)),
    "Isya": (time(18, 45), time(19, 45), time(21, 0)),
}


def tentukan_waktu_sholat(now_dt: datetime, override_sholat: Optional[str] = None) -> tuple[str, str]:
    if override_sholat:
        if override_sholat not in JADWAL_SHOLAT:
            raise HTTPException(status_code=400, detail="Nama waktu sholat tidak valid.")
        _, batas_tepat, _ = JADWAL_SHOLAT[override_sholat]
        status = "Tepat Waktu" if now_dt.time() <= batas_tepat else "Terlambat"
        return override_sholat, status

    current_t = now_dt.time()
    for nama_sholat, (mulai, batas_tepat, akhir) in JADWAL_SHOLAT.items():
        if mulai <= current_t <= akhir:
            status = "Tepat Waktu" if current_t <= batas_tepat else "Terlambat"
            return nama_sholat, status

    raise HTTPException(
        status_code=400,
        detail="Saat ini di luar jam absensi sholat. Kirim parameter waktu_sholat jika sedang uji coba.",
    )


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid.")
    return img


def extract_single_embedding(img: np.ndarray) -> list[float]:
    faces = face_app.get(img)
    if len(faces) == 0:
        raise HTTPException(
            status_code=422,
            detail="Wajah tidak terdeteksi. Pastikan wajah menghadap kamera dan pencahayaan cukup.",
        )
    if len(faces) > 1:
        raise HTTPException(
            status_code=422,
            detail="Terdeteksi lebih dari satu wajah. Absenkan satu santri secara bergiliran.",
        )

    emb = faces[0].embedding.astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm == 0:
        raise HTTPException(status_code=500, detail="Gagal menormalkan embedding wajah.")
    return (emb / norm).tolist()


@app.get("/")
def health_check():
    return {"status": "ok", "service": "InsightFace + Supabase Absensi Sholat"}


@app.get("/santri")
def daftar_santri(q: Optional[str] = Query(default=None), limit: int = Query(default=50, le=200)):
    """Melihat daftar santri dari tabel Data_Santri untuk membantu enrollment."""
    query = supabase.table("Data_Santri").select('"ID", "Nama", "Kelas", "Kamar"').limit(limit)
    if q:
        query = query.ilike("Nama", f"%{q.strip()}%")
    res = query.execute()
    return {"data": res.data or []}


@app.post("/santri/{santri_id}/enroll")
async def enroll_wajah_santri(santri_id: int, files: List[UploadFile] = File(...)):
    """Mendaftarkan 1 atau beberapa foto wajah santri berdasarkan ID di Data_Santri."""
    if not files:
        raise HTTPException(status_code=400, detail="Minimal unggah 1 foto wajah.")

    santri_res = (
        supabase.table("Data_Santri")
        .select('"ID", "Nama", "Kelas", "Kamar"')
        .eq("ID", santri_id)
        .limit(1)
        .execute()
    )
    if not santri_res.data:
        raise HTTPException(status_code=404, detail=f"Santri dengan ID {santri_id} tidak ditemukan.")

    santri = santri_res.data[0]
    rows_to_insert = []

    for file in files:
        content = await file.read()
        img = decode_image_bytes(content)
        emb_list = extract_single_embedding(img)
        rows_to_insert.append({
            "santri_id": santri_id,
            "embedding": emb_list,
        })

    supabase.table("face_embeddings").insert(rows_to_insert).execute()

    return {
        "message": f"Berhasil mendaftarkan {len(rows_to_insert)} sampel wajah untuk {santri['Nama']}.",
        "santri": santri,
        "total_samples_added": len(rows_to_insert),
    }


@app.post("/absensi/wajah")
async def absensi_via_wajah(
    file: UploadFile = File(...),
    waktu_sholat: Optional[str] = Form(default=None),
    kamar: Optional[str] = Form(default=None),
):
    """Menerima foto wajah dari web HP, mencocokkan ke Supabase, dan menyimpan absensi sholat."""
    now_dt = datetime.now(WIB)
    nama_sholat, status_sholat = tentukan_waktu_sholat(now_dt, waktu_sholat)

    content = await file.read()
    img = decode_image_bytes(content)
    probe_emb = extract_single_embedding(img)

    rpc_res = supabase.rpc(
        "match_face_embedding",
        {
            "query_embedding": probe_emb,
            "match_count": 5,
        },
    ).execute()

    candidates = rpc_res.data or []
    if kamar:
        candidates = [c for c in candidates if str(c.get("kamar", "")).lower() == kamar.strip().lower()]

    if not candidates:
        raise HTTPException(status_code=404, detail="Belum ada data embedding wajah yang cocok.")

    best = candidates[0]
    best_score = float(best["similarity"])

    if best_score < SIMILARITY_THRESHOLD:
        raise HTTPException(
            status_code=401,
            detail=f"Wajah belum dikenali (skor kemiripan tertinggi: {round(best_score, 3)}).",
        )

    matched_santri_id = best["santri_id"]
    tanggal_str = now_dt.strftime("%Y-%m-%d")
    jam_str = now_dt.strftime("%H:%M:%S")

    # Cek apakah sudah absen pada tanggal & waktu sholat yang sama
    existing = (
        supabase.table("absensi_sholat")
        .select("id, jam_absen, status, similarity")
        .eq("santri_id", matched_santri_id)
        .eq("tanggal", tanggal_str)
        .eq("waktu_sholat", nama_sholat)
        .limit(1)
        .execute()
    )

    if existing.data:
        prev = existing.data[0]
        return {
            "recognized": True,
            "already_recorded": True,
            "message": f"{best['nama']} sudah tercatat absen {nama_sholat} hari ini ({prev['jam_absen']}).",
            "santri": {
                "id": matched_santri_id,
                "nama": best["nama"],
                "kelas": best["kelas"],
                "kamar": best["kamar"],
            },
            "absensi": {
                "tanggal": tanggal_str,
                "waktu_sholat": nama_sholat,
                "jam_absen": prev["jam_absen"],
                "status": prev["status"],
                "similarity": prev["similarity"],
            },
        }

    insert_res = (
        supabase.table("absensi_sholat")
        .insert({
            "santri_id": matched_santri_id,
            "tanggal": tanggal_str,
            "waktu_sholat": nama_sholat,
            "jam_absen": jam_str,
            "status": status_sholat,
            "similarity": round(best_score, 4),
        })
        .execute()
    )

    return {
        "recognized": True,
        "already_recorded": False,
        "message": f"Absensi {nama_sholat} tercatat untuk {best['nama']} ({status_sholat}).",
        "santri": {
            "id": matched_santri_id,
            "nama": best["nama"],
            "kelas": best["kelas"],
            "kamar": best["kamar"],
        },
        "absensi": insert_res.data[0] if insert_res.data else {
            "tanggal": tanggal_str,
            "waktu_sholat": nama_sholat,
            "jam_absen": jam_str,
            "status": status_sholat,
            "similarity": round(best_score, 4),
        },
    }


@app.get("/absensi/rekap")
def rekap_absensi(
    tanggal: str = Query(default_factory=lambda: datetime.now(WIB).strftime("%Y-%m-%d")),
    waktu_sholat: Optional[str] = Query(default=None),
):
    """Mengambil rekap absensi sholat beserta nama, kelas, dan kamar santri."""
    query = (
        supabase.table("absensi_sholat")
        .select('id, santri_id, tanggal, waktu_sholat, jam_absen, status, similarity, "Data_Santri"("Nama", "Kelas", "Kamar")')
        .eq("tanggal", tanggal)
        .order("jam_absen", desc=False)
    )
    if waktu_sholat:
        query = query.eq("waktu_sholat", waktu_sholat)

    res = query.execute()
    return {
        "tanggal": tanggal,
        "waktu_sholat": waktu_sholat or "Semua",
        "total_hadir": len(res.data or []),
        "data": res.data or [],
    }
