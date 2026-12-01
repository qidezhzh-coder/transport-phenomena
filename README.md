# transport-phenomena

Python programs for the AI-assisted laboratories of Transport Phenomena in
Biomedical Engineering (UC3M), Guide 2.

Qide Zhengzhao, Laura López del Águila

| Folder | Laboratory | Program |
|---|---|---|
| [`lab1_stokes_drag/`](lab1_stokes_drag/) | Lab 1 — Stokes drag, rising bubbles | `rising_bubbles_v3.py` |
| [`lab2_diffusion/`](lab2_diffusion/) | Lab 2 — Diffusion, ink in water | `diffusion.py` |

Each folder contains the runnable script, `requirements.txt`, a `README.md`
and `AI_prompts.txt`, the full chronological prompt history. The videos are
not included.

```bash
pip install -r lab1_stokes_drag/requirements.txt
python lab1_stokes_drag/rising_bubbles_v3.py --selftest
python lab2_diffusion/diffusion.py --test
```
