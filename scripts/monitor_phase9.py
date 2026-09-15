import os
import sys
import time

LOG_PATH = os.path.join(os.getcwd(), 'outputs', 'brain_plane_classification', 'logs', 'phase9_training.log')
CKPT_PATH = os.path.join(os.getcwd(), 'outputs', 'brain_plane_classification', 'checkpoints', 'latest_checkpoint.pth')

def main():
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    print("\n" + "="*80)
    print("PHASE 9 FETAL BRAIN PLANE CLASSIFICATION -- LIVE MONITOR")
    print(f"Monitoring Log File : {LOG_PATH}")
    print(f"Resumable Checkpoint: {CKPT_PATH}")
    print("NOTE: Pressing Ctrl+C here only DETACHES the monitor. Training continues in background!")
    print("      If training process is stopped, it automatically resumes on next start.")
    print("="*80 + "\n", flush=True)

    if not os.path.exists(LOG_PATH):
        print("Waiting for training process to initialize log file...", flush=True)
        while not os.path.exists(LOG_PATH):
            time.sleep(1)

    with open(LOG_PATH, 'r', encoding='utf-8', errors='ignore') as f:
        # Stream existing content
        existing = f.read()
        if existing:
            sys.stdout.write(existing)
            sys.stdout.flush()

        try:
            while True:
                line = f.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.3)
        except KeyboardInterrupt:
            print("\n" + "-"*80)
            print("[MONITOR] Detached from Phase 9 live log.")
            print("[MONITOR] Training is STILL RUNNING safely in the background.")
            print("[MONITOR] Re-run 'python scripts/monitor_phase9.py' anytime to monitor again.")
            print("-"*80 + "\n", flush=True)

if __name__ == '__main__':
    main()
