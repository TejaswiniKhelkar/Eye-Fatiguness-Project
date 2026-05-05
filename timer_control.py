import time

def run_timer(seconds=20):
    print(f"Scanning will run for {seconds} seconds...")
    start = time.time()

    while True:
        elapsed = time.time() - start
        remaining = int(seconds - elapsed)

        if remaining <= 0:
            print("Time finished")
            break

        print(f"{remaining}s remaining", end="\r")
        time.sleep(1)

    return True