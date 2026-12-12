import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from common import FS, C, D, save
from praatio import textgrid
from scipy import signal
from scipy.io import wavfile
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from wordfreq import zipf_frequency

torch.set_num_threads(6)
path = Path("models/gpt2")
weights = path / "model.safetensors"


def events(r):
    t = textgrid.openTextgrid(
        str(D / f"stimuli/audio{r:02}.TextGrid"), includeEmptyIntervals=False
    )
    words = [
        (a, w.lower())
        for a, b, w in t.getTier("words").entries
        if w.lower() not in ["sil", "sp", "<unk>", "spn"]
    ]
    ph = [
        a
        for a, b, w in t.getTier("phones").entries
        if w.lower() not in ["sil", "sp", "spn"]
    ]
    on, w = zip(*words)
    return np.array(on), list(w), np.array(ph)


@torch.inference_mode()
def language(r, model, tok):
    on, words, ph = events(r)
    ids = [tok.eos_token_id]
    ends = []
    for w in words:
        ids.extend(tok.encode(" " + w, add_special_tokens=False))
        ends.append(len(ids) - 1)
    assert len(ids) <= 1024
    x = torch.tensor([ids], device=model.device)
    out = model(x, output_hidden_states=True, use_cache=False)
    nll = torch.nn.functional.cross_entropy(
        out.logits[0, :-1], x[0, 1:], reduction="none"
    ).cpu().numpy() / np.log(2)
    bits = np.add.reduceat(nll, [0] + ends[:-1])
    H = torch.stack([z[0, ends] for z in out.hidden_states[1:]]).cpu().numpy()
    freq = np.array([zipf_frequency(w, "en") for w in words])
    save(C / f"l{r:02}.npz", on=on, words=words, ph=ph, bits=bits, freq=freq, H=H)
    print("GPT-2", r, H.shape, bits.mean(), flush=True)


def audio(r):
    fs, a = wavfile.read(D / f"stimuli/audio{r:02}.wav")
    a = a.astype("f")
    if a.ndim == 2:
        a = a[:, np.argmax(a.std(0))]
    a /= abs(a).max()
    # Rectification then low-pass to retain speech modulations.
    env = signal.sosfiltfilt(signal.butter(4, 20, fs=fs, output="sos"), abs(a))
    env = signal.resample_poly(env, FS, fs).clip(0) ** 0.6
    save(C / f"a{r:02}.npz", env=env, wave=a[: fs * 10], fs=fs)
    print("WAV", r, len(env) / FS, flush=True)


if __name__ == "__main__":
    model = None
    while True:
        for r in range(1, 21):
            if (D / f"stimuli/audio{r:02}.wav").exists() and not (
                C / f"a{r:02}.npz"
            ).exists():
                audio(r)
        if model is None and weights.exists() and weights.stat().st_size == 548105171:
            assert (
                hashlib.sha256(weights.read_bytes()).hexdigest()
                == "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
            )
            tok = GPT2TokenizerFast.from_pretrained(path, local_files_only=True)
            model = (
                GPT2LMHeadModel.from_pretrained(path, local_files_only=True)
                .eval()
                .to("mps" if torch.backends.mps.is_available() else "cpu")
            )
            print("Device", model.device, flush=True)
            for r in range(1, 21):
                language(r, model, tok)
        if model is not None and len(list(C.glob("a??.npz"))) == 20:
            break
        time.sleep(6)
