"""Draw and encode workshop videos on macOS or Linux."""

from pathlib import Path

from PIL import ImageFont


def font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(family, size)
    except OSError:
        return ImageFont.load_default(size=size)


def write_mp4(path, frames, fps, size):
    import imageio_ffmpeg

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=fps,
        codec="libx264",
        quality=8,
        ffmpeg_log_level="error",
        macro_block_size=2,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.size != size or frame.mode != "RGB":
                raise ValueError(f"Expected RGB frames of size {size}")
            writer.send(frame.tobytes())
    finally:
        writer.close()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"MP4 encoding failed: {path}")
