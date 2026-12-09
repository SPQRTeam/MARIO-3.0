import cv2 as cv
import subprocess

class FFmpegVideoWriter:
    """Drop-in replacement for cv.VideoWriter using multi-threaded FFmpeg."""

    def __init__(self, path, fps, frame_size, codec="libx264"):
        width, height = frame_size
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "yuv420p",          # <-- 1. tell FFmpeg input is already yuv420p
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
        ]

        if codec == "h264_nvenc":  # NVIDIA GPU (fastest if available)
            cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "23"]
        else:  # Multi-threaded CPU (works everywhere)
            cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]

        cmd += ["-pix_fmt", "yuv420p", str(path)]

        # Large stdin buffer reduces syscall overhead when feeding full frames
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            bufsize=width * height * 3 // 2,  # <-- 2. exact size of one yuv420p frame
        )

    def write(self, frame):
        yuv = cv.cvtColor(frame, cv.COLOR_BGR2YUV_I420)  # <-- 3. fast multi-threaded SIMD convert
        # memoryview writes directly from the NumPy buffer without copying to bytes
        self.proc.stdin.write(memoryview(yuv))

    def release(self):
        if self.proc is None:
            return
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        self.proc = None
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with status {ret}")