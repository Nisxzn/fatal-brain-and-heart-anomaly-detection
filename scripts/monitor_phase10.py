import os
import time
import sys

LOG_FILE = os.path.join(os.getcwd(), 'outputs', 'phase10_brain_abnormality', 'logs', 'phase10_training.log')

def monitor_log():
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

    print(f"Monitoring log: {LOG_FILE}")
    print("Waiting for training to start (Press Ctrl+C to stop monitoring)...\n")

    while not os.path.exists(LOG_FILE):
        time.sleep(1)
        
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        # Read the current content
        for line in f:
            try:
                print(line, end='', flush=True)
            except UnicodeEncodeError:
                safe_str = line.encode('ascii', errors='replace').decode('ascii')
                print(safe_str, end='', flush=True)

        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            
            try:
                print(line, end='', flush=True)
            except UnicodeEncodeError:
                safe_str = line.encode('ascii', errors='replace').decode('ascii')
                print(safe_str, end='', flush=True)

if __name__ == '__main__':
    try:
        monitor_log()
    except KeyboardInterrupt:
        print("\nStopped monitoring.")
