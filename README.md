# Sharpen Up

Free image upscaling, in two parts.

1. **Web version** (`index.html`): runs fully in your browser with Lanczos resampling, noise cleanup and halo-safe sharpening. Nothing is uploaded. Live on GitHub Pages once you turn it on.
2. **AI version** (`enhance.py`): runs Real-ESRGAN models on your own computer for the highest quality.


## AI version: setup (one time)

1. Install Python 3.10 or newer from python.org.
2. Open a terminal in this folder and run:

```
pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch first by using the command from pytorch.org/get-started. On a Mac with Apple Silicon, the normal install already uses the GPU.

The first run downloads the model you pick (about 17 to 67 MB) and keeps it for next time.

## AI version: use

```
python enhance.py photo.jpg
python enhance.py photo.jpg --scale 4 --model photo
python enhance.py drawing.png --model anime --scale 2
python enhance.py my_folder --scale 4
```

Results go into an `enhanced` folder next to where you run the command.

## Models

| Name | Use it for |
|---|---|
| `photo` | Real photos. Highest quality, slowest. |
| `anime` | Anime, cartoons, illustrations. |
| `fast` | Quick results, noisy or compressed images. |
| `x2` | Gentle native 2x on photos. |

Run `python enhance.py --list-models` to see this list.

## Getting the best quality

- Use `--scale 2` or `--scale 4`. Scales above 4 run the model twice and add little real detail.
- If skin or textures look too smooth or plastic, add `--natural 0.15`.
- If you see an out-of-memory error, add `--tile 256` or `--tile 128`. The script also lowers the tile size automatically.
- A very large output needs a lot of RAM. A 12 MP photo at 4x is about 190 MP. Use `--scale 2` for big files.
- Without a GPU, use `--model fast` and small images, since `photo` on a CPU is very slow.

## What it cannot do

AI upscaling guesses plausible detail, so it can alter fine textures, text and faces. For heavily damaged faces, run a separate face restorer such as GFPGAN or CodeFormer afterwards.
