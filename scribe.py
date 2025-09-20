#!/usr/bin/env python3
import os, sys, re, argparse, math
from datetime import timedelta
import pandas as pd

from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from pathlib import Path

# ---- helpers ----
def ts(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))

def chunk_utterances(words, speaker_by_time, max_gap=0.8):
    """Group consecutive words by same speaker and short gaps."""
    utterances = []
    cur = {"speaker": None, "start": None, "end": None, "text": []}
    last_end = None
    for w in words:
        w_start, w_end, token = w["start"], w["end"], w["word"]
        spk = speaker_by_time(w_start, w_end)
        gap = (w_start - last_end) if last_end is not None else 0
        if (cur["speaker"] != spk) or (gap > max_gap):
            if cur["text"]:
                cur["end"] = last_end
                utterances.append(cur)
            cur = {"speaker": spk, "start": w_start, "end": None, "text": [token]}
        else:
            cur["text"].append(token)
        last_end = w_end
    if cur["text"]:
        cur["end"] = last_end
        utterances.append(cur)
    # finalize text
    for u in utterances:
        # collapse spaces before punctuation from Whisper tokens
        txt = "".join(u["text"])
        txt = re.sub(r"\s+([,.!?;:])", r"\1", txt)
        txt = re.sub(r"\s{2,}", " ", txt).strip()
        u["text"] = txt
    return utterances

def classify_role(text, speaker, professor_name):
    q = text.strip()
    if q.endswith("?") or re.match(r"^(who|what|when|where|why|how|do|does|did|can|could|would|should|is|are)\b", q.lower()):
        return "Question"
    if professor_name and speaker and speaker.lower().startswith(professor_name.lower()):
        return "Professor"
    return "Comment"

def couple_q_and_a(rows, professor_name):
    """Mark professor responses occurring within ~75s after a question as Answer."""
    last_q_idx = None
    for i, r in enumerate(rows):
        if r["role"] == "Question":
            last_q_idx = i
            continue
        # Promote prof turns after a question to Answer
        if last_q_idx is not None and r["role"] == "Professor":
            if r["start_sec"] - rows[last_q_idx]["start_sec"] <= 75:
                r["role"] = "Answer"
            else:
                last_q_idx = None
    return rows

def naive_summary(text, limit=25):
    # fallback one-sentence "summary": strip to ~limit words
    words = text.split()
    return " ".join(words[:limit]).rstrip(",.;:") + ("..." if len(words) > limit else "")

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help=".m4a/.wav/.mp4")
    ap.add_argument("--prof", default="Prof. Staats", help="Professor display name for role tagging")
    ap.add_argument("--enroll_dir", default="enroll", help="Optional enrollment wavs for name mapping")
    ap.add_argument("--model", default="medium", help="Whisper size: small/medium/large-v3")
    ap.add_argument("--outdir", default="out", help="Output folder")
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    # 1) Transcribe with Whisper (word timestamps on)
    print("Transcribing...")
    model = WhisperModel(args.model, device="auto", compute_type="auto")
    segments, info = model.transcribe(
        args.audio, vad_filter=True, word_timestamps=True
    )
    all_words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                all_words.append({"start": w.start, "end": w.end, "word": w.word})

    # 2) Diarize with pyannote
    print("Diarizing...")
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("ERROR: Set HF_TOKEN env var for pyannote models.", file=sys.stderr)
        sys.exit(1)
    diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)
    diar = diar_pipe(args.audio)
    segments = []
    for turn, _, spk in diar.itertracks(yield_label=True):
        segments.append({"start": turn.start, "end": turn.end, "speaker": spk})
    segments.sort(key=lambda x: x["start"])

    # 3) Function: time window -> speaker label
    def speaker_by_time(t0, t1):
        # find segment overlapping midpoint
        mid = (t0 + t1) / 2.0
        for s in segments:
            if s["start"] <= mid <= s["end"]:
                return s["speaker"]
        return "UNKNOWN"

    # 4) Utterance chunking
    utts = chunk_utterances(all_words, speaker_by_time)

    # 5) Optional: map speakers to names (simple stable mapping by first appearance)
    # You can plug in embeddings + enrollment here if you want higher fidelity.
    speaker_map = {}
    next_letter = 0
    def label_for(spk):
        nonlocal next_letter
        if spk not in speaker_map:
            speaker_map[spk] = f"SPEAKER_{next_letter:02d}"
            next_letter += 1
        return speaker_map[spk]

    rows = []
    for u in utts:
        spk = label_for(u["speaker"])
        role = classify_role(u["text"], spk, args.prof)
        rows.append({
            "start": ts(u["start"]),
            "start_sec": u["start"],
            "end": ts(u["end"]),
            "speaker": spk if role != "Professor" else args.prof,
            "role": role,
            "utterance": u["text"],
        })

    rows = sorted(rows, key=lambda r: r["start_sec"])
    rows = couple_q_and_a(rows, args.prof)

    # 6) Summaries (use naive fallback; replace with your LLM if desired)
    for r in rows:
        r["summary"] = naive_summary(r["utterance"], limit=22)

    # 7) Export CSV + HTML
    df = pd.DataFrame(rows)[["start", "speaker", "role", "utterance", "summary"]]
    csv_path = Path(args.outdir) / (Path(args.audio).stem + "_scribe.csv")
    html_path = Path(args.outdir) / (Path(args.audio).stem + "_scribe.html")
    pdf_path = Path(args.outdir) / (Path(args.audio).stem + "_scribe.pdf")
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    # Simple HTML table for PDF
    html = [
        "<html><head><meta charset='utf-8'><style>",
        "body{font-family: -apple-system, Helvetica, Arial; margin:24px;}",
        "table{border-collapse:collapse;width:100%}",
        "th,td{border:1px solid #ddd;padding:8px;vertical-align:top}",
        "th{background:#f5f5f5;text-align:left}",
        ".ts{white-space:nowrap;color:#555}",
        ".role{font-weight:600}",
        "</style></head><body>",
        f"<h2>Scribe — {Path(args.audio).stem}</h2>",
        "<table><tr><th>Time</th><th>Speaker</th><th>Role</th><th>Utterance</th><th>Summary</th></tr>"
    ]
    for r in rows:
        html.append(f"<tr><td class='ts'>{r['start']}</td><td>{r['speaker']}</td><td class='role'>{r['role']}</td><td>{r['utterance']}</td><td>{r['summary']}</td></tr>")
    html.append("</table></body></html>")
    Path(html_path).write_text("\n".join(html), encoding="utf-8")
    print(f"Wrote {html_path}")
    try:
        # Optional PDF
        from weasyprint import HTML
        HTML(string="\n".join(html)).write_pdf(str(pdf_path))
        print(f"Wrote {pdf_path}")
    except ImportError:
        print("PDF generation skipped (WeasyPrint not available)")
    except Exception as e:
        print("PDF generation skipped (WeasyPrint issue?):", e)

if __name__ == "__main__":
    main()
