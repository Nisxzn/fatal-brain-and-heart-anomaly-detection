import os
import glob
import re
import time
import sys

def get_latest_log_path():
    tasks_dir = os.path.expanduser(
        r"~/.gemini/antigravity-ide/brain/5dc8ca68-7422-4336-854e-2c48e6ec8129/.system_generated/tasks"
    )
    task_logs = glob.glob(os.path.join(tasks_dir, "task-*.log"))
    if not task_logs:
        return os.path.join(tasks_dir, "task-207.log")
    
    # Sort by modification time to get the most recent active log
    task_logs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return task_logs[0]

def main():
    log_path = get_latest_log_path()
    print(f"\nTarget Log: {log_path}")

    if not os.path.exists(log_path):
        print(f"Waiting for log file at {log_path}...")
        while not os.path.exists(log_path):
            time.sleep(1)

    print("\n" + "="*80)
    print("PHASE 7 TRAINING — LIVE DYNAMIC PROGRESS BAR (RESUMED)")
    print("Shows live percentage, visual bar, elapsed/remaining time, speed, and loss")
    print("Press Ctrl+C anytime to exit monitor (training will continue in background)")
    print("="*80 + "\n")

    last_bar = ""
    last_epoch_info = ""

    try:
        while True:
            # Check if a newer log was created
            newest_log = get_latest_log_path()
            if newest_log != log_path and os.path.exists(newest_log):
                log_path = newest_log

            file_size = os.path.getsize(log_path)
            read_size = min(file_size, 8192)
            
            if file_size > 0:
                with open(log_path, 'rb') as f:
                    if file_size > read_size:
                        f.seek(file_size - read_size)
                    data = f.read().decode('utf-8', errors='ignore')

                # Find latest epoch milestone if present
                epoch_matches = re.findall(r'(\[(?:ImageOnly|ROIGuided)\].*?epochs?\)|(?:Head|FT) Epoch \d+/\d+.*?(?:\(Val AUC:.*?\)|Val Acc: [\d\.]+))', data)
                if epoch_matches and epoch_matches[-1] != last_epoch_info:
                    last_epoch_info = epoch_matches[-1]
                    sys.stdout.write(f"\n[Epoch Milestone] {last_epoch_info}\n")
                    sys.stdout.flush()

                # Find latest progress bar
                bars = re.findall(r'(?:Train|Val|Test)\s*\[[^\]]+\]:\s*\d+%.*?(?=\r|\n|$)', data)
                if bars:
                    curr_bar = bars[-1].strip()
                    if curr_bar != last_bar:
                        last_bar = curr_bar
                        sys.stdout.write(f"\r\033[K{curr_bar}")
                        sys.stdout.flush()

            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n\nDetached from live monitor. Training is still running in background.")

if __name__ == '__main__':
    main()
