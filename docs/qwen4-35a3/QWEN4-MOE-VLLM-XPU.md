# How to Run Qwen4-35B on an Intel Arc Pro B70 (Step-by-Step Guide)

This guide shows you how to run **Qwen4-35B-A3B**—a large, fast AI language model—on your own Linux PC using a single **Intel Arc Pro B70** graphics card. Once it is running, your computer hosts a private, ChatGPT-style API on port `8000` that coding tools or chat apps can connect to.

> **Why is this guide a bit custom?**
> At the time this was written, the official **vLLM** server software didn't support Qwen4 on Intel GPUs yet. So instead of just downloading a ready-made container, we apply a community patch to build our own Docker image and tweak one small config file.

> **Note on the speed numbers:** The speed numbers near the bottom of this page come from a single test session on one card—not the cookbook's formal 5-run benchmark suite. Treat them as a realistic preview, not an official benchmark.

---

## Plain-English Glossary (What the Acronyms Mean)

You don't need to memorize these, just refer back if you see an unfamiliar term:

- **vLLM:** The server program that loads the AI model onto your graphics card and answers prompts.
- **XPU:** Intel's name for running AI code on Intel GPUs.
- **INT4 / W4A16 (Quantization):** Compressing the AI model's weights (like compressing a photo into a JPEG) so a huge 35-billion-parameter model fits onto one 32 GB graphics card.
- **Context length (`153,600` tokens):** How much text the AI can "remember" in a single conversation—roughly **115,000 words** (about the length of a novel).
- **MTP2 (Speculative Decoding):** A speed trick where the AI guesses 2 words ahead at a time and verifies them in one step. It makes replies about 50% faster without changing the answers.
- **Docker:** A tool that packages the exact software and Python libraries into an isolated box ("container") so you don't mess up your main Linux system.
- **Symlink (Symbolic Link):** A file shortcut. It lets us pretend a folder has all the huge model files inside it without copying 40 GB of data twice.

---

## What You Need Before Starting

**Hardware:**
- **1× Intel Arc Pro B70** graphics card (32 GB VRAM) running on Linux with the `xe` kernel driver.
- **At least 32 GB of system RAM** (48 GB or more is comfortable). The model stores a ~19 GB lookup table in regular RAM.
- **At least 90 GB of free disk space** for the 43 GB model, the ~23 GB Docker image, and build headroom.

**Software:**
- **Linux** with **Docker** installed (and permission to run `docker` commands).
- **Git** and **Python 3** with `pip`.

---

## Step 1: Check Your Computer

Open a terminal and run these three commands to make sure your PC sees the Intel GPU and has enough RAM:

```bash
lspci | grep -i "vga\|display"
ls -l /dev/dri
free -g
```

What to look for:
- Your Intel Arc GPU should appear in the `lspci` output.
- `/dev/dri` should show `renderD128` (and if your CPU also has built-in graphics, your Arc card is usually `renderD129`).
- `free -g` should show at least `60` under the `total` column for `Mem:`.

---

## Step 2: Download This Cookbook Repository

We need two files from this repository: a code patch for vLLM and a launch script. Clone the repo into your home folder:

```bash
cd ~
git clone https://github.com/duncanmcqueen/intel-arc-pro-b70-inference-cookbook.git
```

---

## Step 3: Download the AI Model & Make the "Shortcut" Folder

### Why do we need a second folder?
The downloaded model calls itself `qwen4_moe` inside its `config.json` file. However, our patched vLLM only activates its fast Intel GPU shortcut when the config says `qwen4_exp`.

If we don't change those 3 lines, vLLM falls back to a slower backup loader that tries to dump **38.15 GiB** onto your 32 GB graphics card and immediately crashes (`OutOfMemoryError`).

Instead of editing the original download, we create a second folder (`...-exp`) filled with **shortcuts (symlinks)** to the real model files, plus one real `config.json` with those 3 names updated.

### Run these commands:

```bash
# 1. Install the Hugging Face download tool
pip install -U huggingface_hub

# 2. Download the exact tested version of the model (this is large and takes a while)
mkdir -p ~/qwen4/models
hf download Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency \
  --revision 5adb0e01e6f878e138f7fed72e864ba0e74b0733 \
  --local-dir ~/qwen4/models/Qwen4-35B-A3B-INT4-W4A16

# 3. Create the shortcut ("overlay") folder
cd ~/qwen4/models
mkdir -p Qwen4-35B-A3B-INT4-W4A16-exp
cd Qwen4-35B-A3B-INT4-W4A16-exp

# 4. Link all files from the real folder, then remove the shortcut to config.json
ln -s ../Qwen4-35B-A3B-INT4-W4A16/* .
rm config.json

# 5. Create a real config.json with the 3 renamed keys
python3 - <<'PY'
import json

cfg = json.load(open("../Qwen4-35B-A3B-INT4-W4A16/config.json"))
cfg["model_type"] = "qwen4_exp"
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["text_config"]["model_type"] = "qwen4_exp_text"
json.dump(cfg, open("config.json", "w"), indent=2)
PY
```

When you are done, your `~/qwen4/models` folder should look like this:

```text
~/qwen4/models/
  Qwen4-35B-A3B-INT4-W4A16/       <-- the real downloaded model files
  Qwen4-35B-A3B-INT4-W4A16-exp/   <-- shortcuts + the edited config.json
```

*(Note: Because the shortcuts point to `../Qwen4-35B-A3B-INT4-W4A16/`, Docker must be given access to the parent `~/qwen4/models` folder—not just the `-exp` folder. Our launch script handles this automatically.)*

---

## Step 4: Build the Custom Docker Image

Next, we build a Docker image called `qwen4-vllm:7c02656e8b`. It starts from an exact Intel vLLM base image, installs the matching `transformers` library, and applies the Intel Qwen4 patch.

*(Technical note: The base image stores two copies of vLLM internally. The Dockerfile below patches both copies so they stay in sync—missing one causes a `NotImplementedError` crash.)*

Run these commands to create the build folder, copy the patch, write the `Dockerfile`, and build the image:

```bash
mkdir -p ~/qwen4/build
cd ~/qwen4/build

# Copy the patch from the cookbook repo you cloned in Step 2
cp ~/intel-arc-pro-b70-inference-cookbook/patches/qwen4-exp-7c02656e8b.patch .

# Create the Dockerfile
cat <<'EOF' > Dockerfile
FROM vllm/vllm-openai-xpu@sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3

RUN pip install --no-deps --no-cache-dir \
    "git+https://github.com/huggingface/transformers.git@dab8c6c8b156ba65ec42a8f31ec7e64ff31d9a39"

COPY qwen4-exp-7c02656e8b.patch /tmp/qwen4_exp.patch

RUN cd /vllm-workspace && patch -p1 --batch --forward < /tmp/qwen4_exp.patch && \
    rm -rf /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp && \
    cp -r /vllm-workspace/vllm/models/qwen4_exp \
          /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp && \
    for SP in /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp \
              /vllm-workspace/vllm/models/qwen4_exp; do \
      find "$SP" -name __pycache__ -type d -exec rm -rf {} + ; \
      find "$SP" -name '*.py' -exec sed -i \
        's/from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig/from transformers import Qwen4MoeConfig as Qwen4ExpConfig, Qwen4MoeTextConfig as Qwen4ExpTextConfig/' {} + ; \
    done
EOF

# Build the Docker image (this will download the base image and take several minutes)
docker build -t qwen4-vllm:7c02656e8b .
```

---

## Step 5: Start the AI Server

Now launch the server using the cookbook's script. The three arguments are:
1. Where your models live (`"$HOME/qwen4/models"`)
2. Max context length (`153600`)
3. Port number (`8000`)

```bash
cd ~/intel-arc-pro-b70-inference-cookbook
bash benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh "$HOME/qwen4/models" 153600 8000
```

**Be patient!** The first startup takes about **3 minutes** while it loads the model and warms up the GPU.

Watch the scrolling logs for these **three confirmation lines**:

```text
Resolved architecture: Qwen4ExpForConditionalGeneration
Resolved architecture: Qwen4ExpMTP
...
Application startup complete.
```

> **Stop and check!** If the second line says `TransformersMultiModalMoEForConditionalGeneration` instead of `Qwen4ExpMTP`, something went wrong with your `-exp` shortcut folder in Step 3. Press `Ctrl+C` to stop and double-check Step 3.

Leave this terminal window open—the server is running inside it! (Press `Ctrl+C` whenever you want to shut the server down.)

### Optional launch settings
You can tweak how the server runs by putting environment variables before `bash`:
- **Turn off speculative decoding (baseline):** `MODE=no-spec bash benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh "$HOME/qwen4/models" 153600 8000`
- **Try other guess depths:** `MODE=mtp1` or `MODE=mtp3` (default is `MODE=mtp2`)
- **Add an API password:** Save a secret key into `~/.config/qwen4/api_key` before starting the server (or pass `KEYFILE=/path/to/your_key`).
- **Other defaults:** `UTIL=0.93`, `SEQ=2`, `BATCHED=8192`, `CACHE=on`, `TOOLS=1`, `IMAGE=qwen4-vllm:7c02656e8b`.

*(If you ever run `docker run` manually instead of using the script, check the script for the full command—the two easiest flags to mess up are forgetting `--entrypoint vllm` and mounting only the `-exp` folder instead of the parent `models` folder.)*

---

## Step 6: Test Your AI Server

Open a **second terminal window** (keep the first one running) and send a quick test message.

### Default test (no API key file set)
```bash
# 1. Check that the server lists the "qwen4" model
curl -s http://127.0.0.1:8000/v1/models

# 2. Ask the model to say "OK."
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say OK."}],
       "max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}'
```

### If you set up an API key (`~/.config/qwen4/api_key`)
```bash
KEY=$(cat "${KEYFILE:-$HOME/.config/qwen4/api_key}")

curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $KEY"

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say OK."}],
       "max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}'
```

If you get a JSON response back with `"OK."`, you're done—your local Qwen4 server is live!
- **Tool calls** work automatically using the `qwen3_xml` parser.
- **Thinking / reasoning** (when `enable_thinking` is not set to `false`) is returned in the `reasoning_content` field.

---

## What Speed & Memory Usage to Expect

Measured in a single test session on one Intel Arc Pro B70 (153,600 context, MTP2, thinking off, 40-token prompt, 400-token reply):

| What was measured | Result | In plain English |
|---|---|---|
| **Generation speed (MTP2)** | **112–114 tokens/sec** | ~85 words per second—way faster than you can read. (Can dip near ~100 tok/s on less predictable writing.) |
| **Generation speed (no MTP)** | ~74 tokens/sec | Still fast, but MTP2 gives a ~50% speedup. |
| **Generation speed (MTP1 / MTP3)** | ~108 / ~107 tokens/sec | MTP2 is the sweet spot. |
| **MTP2 acceptance length** | 2.13–2.24 (1.99 on earlier build) | Average tokens accepted per step. |
| **Prompt reading speed (Prefill)** | ~3,100 tokens/sec | Reads a 31,000-token document in ~10 seconds. |
| **GPU memory used by model** | 20.67 GiB | Fits comfortably inside the B70's 32 GB VRAM. |
| **System RAM used (n-gram table)** | 19.07 GiB | Why you need at least 32 GB of system RAM; 48 GB or more is comfortable. |
| **Conversation memory (KV cache)** | 197,889 tokens | Enough room for 1.29× a full 153,600-token chat. |
| **Startup time** | ~2m 55s | Includes a ~40-second GPU warmup. |

---

## Troubleshooting

| Problem you see | What's happening & how to fix it |
|---|---|
| `Connection refused` | The server is still booting up. Wait until the first terminal prints `Application startup complete.` |
| `401 Unauthorized` | Your API key doesn't match (or another container/app is already using port `8000`). Check `docker ps` and your `KEYFILE`. |
| `torch.OutOfMemoryError ... 38.15 GiB` | vLLM isn't using your `-exp` shortcut folder properly. Check Step 3 (`config.json` must be a real file, not a symlink) and make sure you passed the parent `models` folder to the launch script. |
| `NotImplementedError: Qwen4Exp currently supports CUDA and ROCm only` | The patch only updated one of the two vLLM copies inside the Docker image. Re-run Step 4 carefully so both copies are patched. |
| Super slow replies (~9 tokens/sec) | GPU graphs are off. Make sure `VLLM_XPU_ENABLE_XPU_GRAPH=1` is set (the launch script sets this for you). |
| KV cache / out-of-memory errors | Lower the context length (e.g., use `65536` instead of `153600`) or nudge `UTIL` up slightly (e.g., `UTIL=0.95`). |
| Tool calls show up as raw text | Keep `--tool-call-parser qwen3_xml` (the launch script sets this automatically). |

---

## Known Limits & Warnings

- **One huge chat at a time:** At full 153,600-token context, only one giant request fits in memory at once.
- **Text only:** Image input hasn't been tested on Intel XPU here.
- **Compressed model:** Because this is a compressed (INT4) version of Qwen4, it matches the full FP8 model's top-1 answers about 81% of the time in the publisher's tests.
- **Don't run a second heavy GPU app at the same time:** Running two big GPU jobs simultaneously on this card can crash/hang the Linux `xe` driver (`GuC -ENOTRECOVERABLE`).
- **Exact versions matter:** This recipe is pinned to specific commits while upstream Intel/vLLM support is still changing. Don't mix patches or images from Qwen3.8 or Qwen3.6 recipes.

---

## Exact Tested Stack (Do Not Substitute)

| Component | Exact tested value |
|---|---|
| Base Docker image | `vllm/vllm-openai-xpu@sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3` |
| vLLM in base image | `0.35.0rc1.dev208+g9bf392079` |
| `transformers` | commit `dab8c6c8b156ba65ec42a8f31ec7e64ff31d9a39` (`5.26.0.dev0`) |
| Qwen4 XPU patch | [`afierka-intel/vllm` commit `7c02656e8b`](https://github.com/afierka-intel/vllm/commit/7c02656e8b9081e13695b357fec3f7a8a05dfbed), saved at [`patches/qwen4-exp-7c02656e8b.patch`](../../patches/qwen4-exp-7c02656e8b.patch) |
| Model checkpoint | `Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency`, revision `5adb0e01e6f878e138f7fed72e864ba0e74b0733` |
| Quantization | W4A16 GPTQ (routed + shared experts, GDN, QSA) + FP8 n-gram table |
| Context / GPU util / Max seqs | `153600` / `0.93` / `2` |
| Max batched tokens | `8192` |
| KV cache / Prefix caching | `auto` (BF16) / On |
| Speculation / Tool / Reasoning | MTP depth 2 / `qwen3_xml` / `qwen3` |

---

## Credits

- **Intel XPU support:** Artur Fierka ([vllm-project/vllm#71939](https://github.com/vllm-project/vllm/pull/71939), stacked on [vllm-project/vllm#71866](https://github.com/vllm-project/vllm/pull/71866)).
- **Quantized checkpoint:** [Twu31](https://huggingface.co/Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency) (includes `tokenizer-compat/chat_template.jinja`).
- **Base model:** [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **License:** The patch is redistributed under vLLM's Apache-2.0 license.
