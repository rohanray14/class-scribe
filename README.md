# Class Scribe - Zoom Transcription Pipeline

A powerful tool that automatically transcribes Zoom recordings, identifies speakers, and generates structured transcripts with Q&A classification.

## What You'll Get

A CSV (and optional PDF) like:
```
10:12:03 | Alice K. | Question | "Does 15.06 assume prior ENGS 21?" | Student asked about prereqs.
10:12:58 | Prof. Staats | Answer | "No, we'll scaffold tools as we go." | No prereq; scaffolding provided.
10:17:10 | Bob M. | Comment | "…could we compare…" | Student suggested comparing approaches.
```

## Setup (One-time)

### 1. Get Hugging Face Token
1. Go to https://huggingface.co/settings/tokens
2. Create a new token
3. Set it as an environment variable:
   ```bash
   export HF_TOKEN=hf_your_token_here
   ```

### 2. Zoom Settings
1. Sign in at zoom.us → Settings → Recording
2. Enable Cloud recording
3. Under Cloud recording, enable Audio transcript
4. During class, start a Zoom on any laptop in the room and record to cloud
5. After Zoom processes, download "Audio only (.m4a)" file

## Usage

### Basic Usage
```bash
# Activate the virtual environment
source .venv/bin/activate

# Set your Hugging Face token
export HF_TOKEN=hf_your_token_here

# Run the transcription
./scribe.py your_zoom_recording.m4a --prof "Prof. Staats" --outdir out
```

### Advanced Usage
```bash
# Use a different Whisper model (small/medium/large-v3)
./scribe.py recording.m4a --model large-v3 --prof "Dr. Smith"

# Custom output directory
./scribe.py recording.m4a --outdir results --prof "Prof. Johnson"
```

## Output Files

The script generates:
- `recording_scribe.csv` - Structured transcript with timestamps, speakers, roles, and summaries
- `recording_scribe.html` - Formatted HTML version
- `recording_scribe.pdf` - PDF version (if WeasyPrint works)

## Features

- **Automatic Transcription**: Uses OpenAI's Whisper for high-quality speech-to-text
- **Speaker Diarization**: Identifies different speakers using pyannote.audio
- **Q&A Classification**: Automatically detects questions, answers, and comments
- **Smart Coupling**: Links professor responses to student questions
- **Multiple Formats**: Outputs CSV, HTML, and PDF
- **Timestamps**: Precise timing for each utterance

## Tips for Best Results

1. **Audio Quality**: Place the Zoom laptop mid-class if possible; far corners hurt diarization
2. **Microphones**: If the prof uses a lav mic and the room has a separate audience mic, choose the mixed recording track
3. **Speaker Enrollment**: Over time, you can add small enrollment clips for frequent students to improve name mapping (save 5-10s clips as `enroll/student_name.wav`)

## Troubleshooting

- **"Set HF_TOKEN env var"**: Make sure you've set your Hugging Face token
- **PDF generation fails**: This is optional - you'll still get CSV and HTML output
- **Poor speaker separation**: Try placing the recording device closer to the center of the room

## File Structure

```
class-scribe/
├── scribe.py          # Main transcription script
├── .venv/            # Python virtual environment
├── enroll/           # Optional speaker enrollment files
├── out/              # Output directory for results
└── README.md         # This file
```

## Next Steps

Once you have this working, you can:
1. Set up automatic processing with a folder watcher
2. Integrate with Zoom's API for automatic download
3. Add LLM-based summarization for better summaries
4. Create a web interface for easier use

Happy transcribing! 🎙️
