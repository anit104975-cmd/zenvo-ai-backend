import os, uuid, subprocess, shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

DATA = Path(os.getenv("DATA_DIR", "/tmp/zenvo"))
OUT = DATA / "clips"
OUT.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Zenvo AI Clips API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_model = None

def cmd(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-1800:])
    return p.stdout

def whisper():
    global _model
    if _model is None:
        _model = WhisperModel(os.getenv("WHISPER_MODEL", "tiny"), device="cpu", compute_type="int8")
    return _model

@app.get("/")
def home():
    return {"app":"Zenvo AI Clips API","health":"/health","docs":"/docs"}

@app.get("/health")
def health():
    return {"ok": True, "model": os.getenv("WHISPER_MODEL", "tiny")}

@app.post("/api/clip")
async def clip_video(
    video: UploadFile = File(...),
    clip_count: int = Form(3),
    clip_length: int = Form(30),
    aspect: str = Form("9:16"),
    quality: str = Form("1080p")
):
    if not 1 <= clip_count <= 8: raise HTTPException(400, "clip_count must be 1–8")
    if not 10 <= clip_length <= 60: raise HTTPException(400, "clip_length must be 10–60 seconds")
    if aspect not in ("9:16", "16:9"): raise HTTPException(400, "aspect must be 9:16 or 16:9")
    if quality not in ("1080p", "4K"): raise HTTPException(400, "quality must be 1080p or 4K")
    ext = Path(video.filename or "upload.mp4").suffix.lower()
    if ext not in (".mp4", ".mov", ".mkv", ".webm", ".m4v"): raise HTTPException(400, "Upload MP4, MOV, MKV or WebM")
    job = uuid.uuid4().hex[:10]
    jobdir = OUT / job
    jobdir.mkdir()
    src = jobdir / ("source" + ext)
    try:
        with src.open("wb") as f: shutil.copyfileobj(video.file, f)
        if src.stat().st_size > 200 * 1024 * 1024: raise HTTPException(413, "Prototype upload limit: 200 MB")
        duration = float(cmd(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(src)]).strip())
        wav = jobdir / "audio.wav"
        cmd(["ffmpeg","-y","-i",str(src),"-vn","-ac","1","-ar","16000",str(wav)])
        segments, _ = whisper().transcribe(str(wav), vad_filter=True)
        speech = [{"start":float(s.start),"end":float(s.end),"text":s.text.strip()} for s in segments if s.text.strip()]
        # Simple MVP highlight score: speech density plus energetic phrase keywords.
        windows = []
        step = max(6, clip_length // 2)
        for start in range(0, max(1, int(duration)), step):
            end = min(duration, start + clip_length)
            hits = [s for s in speech if s["end"] > start and s["start"] < end]
            text = " ".join(s["text"] for s in hits)
            words = len(text.split())
            energy = sum(text.lower().count(k) for k in ("wow","crazy","amazing","wait","look","no way","insane","oh my"))
            score = min(99, round(35 + min(45, words / max(1, clip_length) * 5) + min(4, energy) * 5, 1))
            windows.append({"start":start,"end":end,"text":text,"score":score})
        windows.sort(key=lambda x:x["score"], reverse=True)
        chosen = []
        for w in windows:
            if all(abs(w["start"]-c["start"]) >= clip_length * .7 for c in chosen):
                chosen.append(w)
            if len(chosen) == clip_count: break
        results = []
        for n, w in enumerate(sorted(chosen, key=lambda x:x["start"]), 1):
            if aspect == "16:9": width,height = ((3840,2160) if quality == "4K" else (1920,1080))
            else: width,height = ((2160,3840) if quality == "4K" else (1080,1920))
            target = jobdir / f"clip_{n}.mp4"
            vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"
            cmd(["ffmpeg","-y","-ss",str(w["start"]),"-i",str(src),"-t",str(w["end"]-w["start"]),"-vf",vf,
                 "-c:v","libx264","-preset","ultrafast","-crf","25","-c:a","aac","-movflags","+faststart",str(target)])
            transcript = w["text"]
            hook = ("WAIT FOR THIS: " + " ".join(transcript.split()[:7])).upper()[:90] if transcript else "WAIT FOR THE BEST PART"
            results.append({"clip":n,"score":w["score"],"start":w["start"],"end":w["end"],"hook":hook,
                            "transcript":transcript,"download_url":f"/api/download/{job}/clip_{n}.mp4"})
        return {"job_id":job,"clips":results,
                "warning":"MVP: highlight ranking is a speech/keyword heuristic, hooks are template-based; this is not a trained viral-moment model."}
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, str(e)[-1800:])

@app.get("/api/download/{job}/{filename}")
def download(job: str, filename: str):
    if "/" in filename or ".." in filename: raise HTTPException(400, "Bad filename")
    path = OUT / job / filename
    if not path.is_file(): raise HTTPException(404, "Clip not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)