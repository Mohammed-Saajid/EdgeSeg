import json
import threading
import time
import psutil

class SystemMonitor:
    def __init__(self, path, interval=5):
        self.path, self.interval = path, interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set(); self.thread.join()

    def _run(self):
        nv = None
        try:
            import pynvml as nv
            nv.nvmlInit()
        except Exception:
            nv = None
        try:
            with self.path.open('a') as f:
                while not self.stop.is_set():
                    row = {'time': time.time(), 'cpu_percent': psutil.cpu_percent(),
                           'ram_bytes': psutil.virtual_memory().used}
                    if nv:
                        for i in range(nv.nvmlDeviceGetCount()):
                            try:
                                h = nv.nvmlDeviceGetHandleByIndex(i)
                                row[f'gpu{i}_util'] = nv.nvmlDeviceGetUtilizationRates(h).gpu
                                row[f'gpu{i}_memory'] = nv.nvmlDeviceGetMemoryInfo(h).used
                            except nv.NVMLError:
                                pass
                    f.write(json.dumps(row)+'\n'); f.flush()
                    self.stop.wait(self.interval)
        finally:
            if nv:
                nv.nvmlShutdown()
