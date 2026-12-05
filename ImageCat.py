"""Shows images inline in iTerm2 through its inline images protocol, in or out of tmux and over SSH:
`icat FILE ...`. Images are shown at a size set by their height and the terminal's
(displayed_height), shrunk to fit in the terminal (pane) below the command, above the path printed
after each and the next prompt. With --complete it prints bash tab completions
(FileFinding.str_to_completions) for `complete -C`, so `icat SUBSTRING<Tab>` completes to images in the
current folder, then in experiments matching SUBSTRING.

In tmux, images pass through tmux to iTerm2, which this allows for its own pane. A tmux on the Mac with
ssh inside it needs `set -g allow-passthrough on` there.
"""
import argparse
import base64
import fcntl
import os
import os.path as osp
import re
import struct
import subprocess
import sys
import termios
import time

def passthrough(s, *, in_tmux):
    """Returns control sequences [s] ended with BEL (ending their OSC), wrapped to pass through tmux if
    [in_tmux].
    """
    seq = f"{s}\a"
    return "\033Ptmux;" + seq.replace("\033", "\033\033") + "\033\\" if in_tmux else seq

# Pixels per point of a PDF's page size: 100 dpi, matplotlib's default, so a figure saved as PDF shows as
# large as saved as PNG
pdf_pixels_per_point = 100 / 72

def image_size(data):
    """Returns the (width, height) in pixels of PNG, JPEG or PDF image [data] (a PDF's first page size,
    if not compressed), or None if not found.
    """
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    elif data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # Start of frame
                height, width = struct.unpack(">HH", data[i + 5:i + 9])
                return width, height
            i += 2 + length
    elif data[:5] == b"%PDF-":
        box = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", data)
        if box is not None:
            x0, y0, x1, y1 = map(float, box.groups())
            return (x1 - x0) * pdf_pixels_per_point, (y1 - y0) * pdf_pixels_per_point
    return None

def displayed_height(height, *, screen_height):
    """Returns the height in screen pixels at which to show an image [height] pixels tall on a
    terminal [screen_height] pixels tall: in proportion up to a tenth of the screen at 32 pixels, then
    rising linearly to a quarter at 256, and in proportion to that above 256.
    """
    if height < 32:
        return screen_height / 10 * height / 32
    elif height <= 256:
        return screen_height * (1 / 10 + (height - 32) / (256 - 32) * (1 / 4 - 1 / 10))
    else:
        return screen_height / 4 * height / 256

# Characters of base64 per FilePart sequence, below the 1 MiB at which tmux (3.4) drops a sequence
part_size = 1_000_000

def image_to_str(f, *, in_tmux, cols, rows, screen_rows, cell_width, cell_height):
    """Returns the control sequences showing image file [f] inline, and the rows it takes. It's shown
    at displayed_height() on a terminal [screen_rows] tall, in cells of [cell_width] x [cell_height]
    pixels, shrunk to fit in [cols] x [rows], or in all [rows] if its size or the cells' (0) isn't
    known. The first sequence saves the cursor and the rest restore it, as tmux moves the cursor to the
    top after each.
    """
    with open(f, "rb") as fh:
        data = fh.read()
    size = image_size(data)
    if size is None or cell_width == 0 or cell_height == 0:
        box = f";height={rows}"
    else:
        scale = displayed_height(size[1], screen_height=screen_rows * cell_height) / size[1]
        image_cols, image_rows = size[0] * scale / cell_width, size[1] * scale / cell_height
        shrink = min(1, cols / image_cols, rows / image_rows)
        cols, rows = max(1, round(image_cols * shrink)), max(1, round(image_rows * shrink))
        box = f";width={cols};height={rows}"

    b64 = base64.b64encode(data).decode()
    name = base64.b64encode(osp.basename(f).encode()).decode()
    return (passthrough(f"\0337\033]1337;MultipartFile=inline=1;size={len(data)};name={name}{box}", in_tmux=in_tmux)
        + "".join(passthrough(f"\0338\033]1337;FilePart={b64[i:i + part_size]}", in_tmux=in_tmux) for i in range(0, len(b64), part_size))
        + passthrough("\0338\033]1337;FileEnd", in_tmux=in_tmux)), rows

if __name__ == "__main__":
    P = argparse.ArgumentParser(description="Show images inline in iTerm2")
    P.add_argument("files", nargs="*",
        help="Image files to show")
    P.add_argument("--complete", nargs=3, metavar=("COMMAND", "WORD", "PREVIOUS_WORD"),
        help="Print completions of WORD, one per line; for bash's `complete -C`, which passes these three")
    args = P.parse_args()

    if args.complete:
        # Nothing printed leaves completion of paths to bash (`complete -o default`)
        word = args.complete[1]
        if word and not "/" in word:
            import FileFinding  # Imported here, as only completion needs it
            print("\n".join(FileFinding.str_to_completions(word, completion_type="image")))
    else:
        # TERM, unlike TMUX, gets through ssh to show a tmux outside it. tmux before 3.3 has no
        # allow-passthrough option and always passes these sequences through.
        in_tmux = bool(os.environ.get("TMUX")) or os.environ.get("TERM", "").startswith(("tmux", "screen"))
        if os.environ.get("TMUX"):
            _ = subprocess.run("tmux set -p allow-passthrough on", shell=True, stderr=subprocess.DEVNULL)

        # Rows less 3 leaves the command, path and prompt on screen
        term_rows, term_cols, width_px, height_px = struct.unpack("HHHH", fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, bytes(8)))
        box = dict(cols=term_cols, rows=term_rows - 3, screen_rows=term_rows, cell_width=width_px // term_cols, cell_height=height_px // term_rows)

        # tmux doesn't know about images, so room is made for each before and moved past after. tmux
        # sends text written just before a passthrough sequence after it, so the room is made in a
        # separate write it has read before the image comes.
        for f in args.files:
            image, rows = image_to_str(f, in_tmux=in_tmux, **box)
            if in_tmux:
                _ = sys.stdout.write("\n" * rows + f"\033[{rows}A")
                _ = sys.stdout.flush()
                time.sleep(0.1)
                _ = sys.stdout.write(image + "\n" * rows + f"{f}\n")
            else:
                _ = sys.stdout.write(f"{image}\n{f}\n")
            _ = sys.stdout.flush()
