FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    APP_DATA_DIR=/app/data \
    MODEL_PATH=/app/data/en-fa.tzf \
    VAD_PATH=/app/data/silero_vad.onnx \
    ASR_BIN=/app/asr_cli

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git ffmpeg ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain for building the pinned tinyasr revision.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG TINYASR_REV=074a32767c4e9a1088355399156372b38ee09354
RUN git clone https://github.com/dkaraush/tinyasr.git /app/tinyasr \
    && git -C /app/tinyasr checkout "${TINYASR_REV}"

RUN mkdir -p /app/asr_src/src /app/data
RUN printf '[package]\nname = "asr_cli"\nversion = "0.1.0"\nedition = "2024"\n\n[dependencies]\ntinyasr = { path = "/app/tinyasr" }\nhound = "3.5"\n' > /app/asr_src/Cargo.toml

RUN cat > /app/asr_src/src/main.rs <<'RS'
use std::{env, fs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        return Err("usage: asr_cli MODEL.tzf VAD.onnx input.tsv".into());
    }

    let asr = fs::read(&args[1])?;
    let vad = fs::read(&args[2])?;
    let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad })
        .map_err(std::io::Error::other)?;

    models.set_threads(1);
    let manifest = fs::read_to_string(&args[3])?;

    for line in manifest.lines() {
        let (id, path) = line.split_once('\t').ok_or("invalid TSV row")?;
        let mut reader = hound::WavReader::open(path)?;
        let spec = reader.spec();

        if spec.sample_rate != 16000 || spec.channels != 1 {
            return Err("audio must be mono 16 kHz WAV".into());
        }

        let samples: Vec<f32> = reader.samples::<i16>()
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|x| x as f32 / 32768.0)
            .collect();

        let mut transcript = String::new();
        for word in tinyasr::Transcription::new(&models, &samples, &["fa"], 1).flatten() {
            if !transcript.is_empty() && !word.join {
                transcript.push(' ');
            }
            transcript.push_str(&word.text);
        }

        println!("{}\t{}", id, transcript.replace(['\n', '\r', '\t'], " "));
    }
    Ok(())
}
RS

RUN cargo build --release --manifest-path /app/asr_src/Cargo.toml \
    && cp /app/asr_src/target/release/asr_cli /app/asr_cli \
    && chmod +x /app/asr_cli

RUN curl -L --fail \
    https://huggingface.co/lombalo/persian-lombalo/resolve/main/en-fa.tzf \
    -o /app/data/en-fa.tzf \
    && curl -L --fail \
    https://huggingface.co/lombalo/persian-lombalo/resolve/main/silero_vad.onnx \
    -o /app/data/silero_vad.onnx

COPY main.py .
EXPOSE 8000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-1024} --workers 1"]
