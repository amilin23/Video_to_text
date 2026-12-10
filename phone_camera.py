"""Use your phone as the camera, microphone and speaker for i-bot.

    python phone_camera.py

Then open the https link it prints (or scan the QR code) on the phone and tap the orange button. The phone
sends its camera and microphone to this computer, which runs everything exactly as
live_camera.py does with the webcam: automatic descriptions, voice questions with the knowledge
base, ElevenLabs voice. The answers play on the phone. Settings: PHONE_* in settings.py; see
phone.py for how it works.

Keys in the window on this computer: space = describe now, a = automatic on/off,
m = mute the phone's microphone, q/Esc = quit (or Ctrl+C). The phone has no buttons: just talk.
"""

from config import parse_args
from live_camera import load_env_files, run_stream


def main() -> None:
    load_env_files()          # before parse_args, which reads the credentials from the environment
    args = parse_args()
    args.phone = True
    if getattr(args, "stream_video", None):
        print("STREAM_VIDEO is ignored here: the phone is the camera.", flush=True)
    run_stream(args)


if __name__ == "__main__":
    main()
