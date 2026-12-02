import signal
import threading

class SafetyController:
    def __init__(self, rtde_c, stop_event=None):
        self.rtde_c = rtde_c
        self.stop_event = stop_event or threading.Event()

    def safe_shutdown(self):
        print("Stopping robot...")
        try:
            self.rtde_c.directTorque([0]*6, True)
            self.rtde_c.speedStop()
            self.rtde_c.stopScript()
        except Exception as e:
            print(f"Exception during shutdown: {e}")
            pass
        print("Robot stopped safely.")

    def handle_sigint(self, signum, frame):
        print("\nInterrupt signal received...")
        self.stop_event.set()
        self.safe_shutdown()

    def register_signals(self):
        signal.signal(signal.SIGINT, self.handle_sigint)