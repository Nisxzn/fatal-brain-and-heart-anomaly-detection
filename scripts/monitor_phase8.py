import os
import time
import sys

LOG_PATH = os.path.join(os.getcwd(), 'outputs', 'video_analysis', 'logs', 'phase8_training.log')

def main():
    print("\n" + "="*80)
    print("PHASE 8 TEMPORAL VIDEO TRAINING — LIVE MONITOR")
    print(f"Monitoring Log File: {LOG_PATH}")
    print("Press Ctrl+C anytime to detach (training continues in the background)")
    print("="*80 + "\n")

    if not os.path.exists(LOG_PATH):
        print("Waiting for training process to initialize log file...")
        while not os.path.exists(LOG_PATH):
            time.sleep(1)

    # Read from beginning and follow
    with open(LOG_PATH, 'r', encoding='utf-8', errors='ignore') as f:
        # Print existing content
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
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nDetached from Phase 8 log. Training is still running in background.")

if __name__ == '__main__':
    main()
