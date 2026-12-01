"""Side-by-side video of two recorded episodes (see render_video.py).

Usage: python report/make_video.py <left.npz> <left label> <right.npz> <right label> <out.mp4> [camera] [fps]
"""
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

left, left_label, right, right_label, out = sys.argv[1:6]
camera = int(sys.argv[6]) if len(sys.argv) > 6 else 0
fps = int(sys.argv[7]) if len(sys.argv) > 7 else 40
DT, EVERY, BAR = 0.1, 2, 60
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
big, small = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 16)
COLORS = ((90, 90, 95), (153, 10, 26))

eps = [np.load(p) for p in (left, right)]
frames = [e['frames'][:, camera] for e in eps]
placed = [np.maximum.accumulate(np.r_[e['placed'][1:], e['final_placed']]) for e in eps]
size = frames[0].shape[1]
total = max(len(f) for f in frames)
writer = imageio.get_writer(out, fps=fps, codec='libx264', quality=8, macro_block_size=1,
                            ffmpeg_params=['-movflags', '+faststart', '-pix_fmt', 'yuv420p'])
for t in list(range(total))+[total-1]*fps:
    canvas = Image.new('RGB', (2*size, size+BAR), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, (f, p, label) in enumerate(zip(frames, placed, (left_label, right_label))):
        i = min(t, len(f)-1)
        canvas.paste(Image.fromarray(f[i]), (k*size, BAR))
        draw.rectangle([k*size, 0, (k+1)*size-1, BAR-1], fill=COLORS[k])
        draw.text((k*size+14, 6), label, font=big, fill=(255, 255, 255))
        status = f'boxes stacked: {int(p[i])} / 4'
        if t >= len(f)-1 and len(f) < total:
            status += '   (done)'
        draw.text((k*size+14, 34), status, font=small, fill=(255, 255, 255))
    stamp = f'{min(t, total-1)*EVERY*DT:5.0f} s   ({fps*EVERY*DT:.0f}x speed)'
    draw.text((2*size-draw.textlength(stamp, font=small)-12, 36), stamp, font=small, fill=(255, 255, 255))
    draw.line([size, 0, size, size+BAR], fill=(255, 255, 255), width=2)
    writer.append_data(np.asarray(canvas))
writer.close()
print(out, 'frames', total+fps, 'seconds', round((total+fps)/fps, 1), 'final boxes', [int(p[-1]) for p in placed])
