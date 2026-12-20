import os
import subprocess
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

BASE_DIR = Path(os.getenv("APP_DATA_DIR", "/app/data"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "en-fa.tzf")))
VAD_PATH = Path(os.getenv("VAD_PATH", str(BASE_DIR / "silero_vad.onnx")))
ASR_BIN = Path(os.getenv("ASR_BIN", "/app/asr_cli"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))

app = FastAPI(title="Lombalo Persian ASR API", version="1.0.0")
asr_lock = threading.Lock()


@app.get("/")
def home():
    return {"status": "online", "service": "Lombalo Persian ASR API"}


@app.get("/health")
def health():
    ready = MODEL_PATH.is_file() and VAD_PATH.is_file() and ASR_BIN.is_file()
    return {
        "status": "healthy" if ready else "not_ready",
        "model": MODEL_PATH.is_file(),
        "vad": VAD_PATH.is_file(),
        "engine": ASR_BIN.is_file(),
    }


def run_asr(audio_path: Path, work_dir: Path) -> str:
    wav_path = work_dir / "audio_16k_mono.wav"
    manifest_path = work_dir / "input.tsv"

    conversion = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-i", str(audio_path),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if conversion.returncode != 0:
        raise RuntimeError("Audio conversion failed. Check the audio format.")

    manifest_path.write_text(
        f"0\t{wav_path.resolve()}\n", encoding="utf-8"
    )

    result = subprocess.run(
        [str(ASR_BIN), str(MODEL_PATH), str(VAD_PATH), str(manifest_path)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )

    rows = [line for line in result.stdout.splitlines() if "\t" in line]
    if not rows:
        raise RuntimeError("ASR engine returned no transcript.")

    transcript = rows[-1].split("\t", 1)[1].strip()
    if not transcript:
        raise RuntimeError("Transcript is empty.")
    return transcript


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not MODEL_PATH.is_file() or not VAD_PATH.is_file() or not ASR_BIN.is_file():
        raise HTTPException(status_code=503, detail="ASR service is not ready.")

    suffix = Path(file.filename or "audio.wav").suffix or ".audio"
    with tempfile.TemporaryDirectory(prefix="lombalo_") as tmp:
        work_dir = Path(tmp)
        audio_path = work_dir / f"upload{suffix}"

        total = 0
        try:
            with audio_path.open("wb") as target:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                        )
                    target.write(chunk)
        finally:
            await file.close()

        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            # One ASR job at a time: protects the small free-tier memory limit.
            with asr_lock:
                transcript = await __import__("asyncio").to_thread(
                    run_asr, audio_path, work_dir
                )
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="Audio processing timed out.")
        except subprocess.CalledProcessError:
            raise HTTPException(status_code=500, detail="Lombalo processing failed.")
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    return {"text": transcript, "language": "fa"}
