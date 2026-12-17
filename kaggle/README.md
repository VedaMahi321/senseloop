# Running SenseLoop on a Kaggle GPU

`senseloop_kaggle.ipynb` clones this repository and the NVIDIA Aerial ISAC SDK, checks that the
GPU path matches the NumPy path (`tests/test_gpu.py`), times both (`examples/benchmark.py`) and
runs many seeds (`examples/multi_seed.py`, mean and 95% interval per metric).

Two ways to start it:

1. **Browser:** kaggle.com > Create > New Notebook > File > Import Notebook > upload `senseloop_kaggle.ipynb`.
   Set Accelerator to GPU, Internet On, keep it Private, then Run All.
2. **Command line:** put your username in `kernel-metadata.json`, place your API token at
   `~/.kaggle/kaggle.json`, then `kaggle kernels push -p kaggle/`.

Internet access in a Kaggle notebook needs a phone-verified account. Free GPU quota is about
30 hours a week, 12 hours per session.
