# Connect a local model

Applications call two functions. `models()` lists model IDs, then `ask(id, question)` returns the ID, answer and a truncation flag. The calling application can keep its interface when the model or engine changes. Each call is independent. A model list means the engine advertises an ID. A successful answer is a stronger check.

## Use a server you already run

On a machine with a trusted, local, OpenAI-compatible chat service, substitute your port and a model ID from the first command. The second command reads its question from standard input.

```sh
python -m runtime --port 8000
echo "What is the capital of France?" | python -m runtime --port 8000 --ask my-model
```

The [client](../runtime/local.py) uses the Python standard library. The request goes to `127.0.0.1` on the chosen port. It never follows redirects or consults a proxy. Check the service's own network and logging settings before sending private text. Some third-party servers can fetch a model on demand or forward requests elsewhere. Use an isolated local service with those features disabled for offline work.

- The client checks `GET /v1/models` before each request. It sends a question only if the exact ID appears in the selected adapter’s list. If the server exposes a status, the client requires `status.value` to equal `loaded`.
- Use `--loaded` for servers that always publish load state. It excludes rows without that field and filters out non-chat model types.
- The client posts a single user message to `/v1/chat/completions`. It reads the first assistant message's text and ignores tool calls and separate reasoning fields. It expects a non-streaming response.
- A missing model, changed model ID, redirect, failed request or empty answer produces an error. There is no implicit fallback or retry. The client never invokes a load, unload or update endpoint.
- Inputs are limited to 8,192 characters and responses to 1 MiB. The request asks for at most 512 generated tokens. These are client limits, independent of the model's context limit.

## Use Transformers Serve

With an existing local instance of [Transformers Serve 5.5.0](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/cli/serving/model_manager.py), include `--transformers-server` when you list models, ask a question or check a round trip. Use the complete IDs returned by the first command. Substitute your own port and names.

```sh
python -m runtime --port 8000 --transformers-server
python -m runtime --port 8000 --transformers-server --check-switch org/a@main org/b@main
```

This server lists the default revision as `org/a` and reports `org/a@main` when answering. The adapter makes the default revision explicit in the list and sends that exact ID. An explicit revision such as `org/b@release` stays unchanged. A different ID in a response still fails the check. A branch name identifies the server's selection. To reproduce a run, also record the checkpoint commit.

On a PC CPU we used the same two local checkpoints in two ways. Transformers and PyTorch ran both experiments. The first loaded the files directly. The second sent requests to Transformers Serve over loopback. SmolLM2‑135M‑Instruct → Qwen2.5‑0.5B‑Instruct → SmolLM2‑135M‑Instruct succeeded in both. The C reference engine has a separate test suite.

## Run the C decoder with real weights

Use a trusted local copy of one of the two [tested checkpoint revisions](#check-model-switching). The native path needs Python 3.11+, NumPy, the `tokenizers` package and the [build tools](../README.md#run-the-c-checks-without-a-model). We tested tokenizers 0.22.2. Each directory needs `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`. Keep the original files together.

```sh
python engine/oss/build.py --native
echo "What is the capital of Italy?" | python -m runtime --native small ../smol --ask small
python -m runtime --native small ../smol --native other ../qwen --check-switch small other
```

The [C code](../engine/oss/dense.h) runs every layer, maintains the key/value cache and selects each next token. It reads tied BF16 embeddings directly from the mapped checkpoint, using AVX2 when available or scalar CPU code. Python validates the configuration and tensor offsets, owns the memory map and feeds tokens back to C. Hugging Face Tokenizers handles text encoding and decoding. The native path has no framework or server fallback.

This implementation supports only the two tested dense layouts and their default single-turn chat formats. It limits a request to 2,048 tokens including up to 96 new tokens. It uses greedy decoding and applies the Qwen checkpoint's 1.1 repetition penalty. The separate mixture-of-experts tests exercise a different architecture.

To send part of the calculation to a second local process, [compare two CPU processes](hardware.md#compare-two-cpu-processes). The optional `--partition` setting applies to every model in the native session.

### Verify with a second implementation

This optional check also requires PyTorch and Transformers. Run it once per folder. For Qwen include its original `generation_config.json`.

```sh
python tools/check_trained.py ../smol
python tools/check_trained.py ../qwen
```

The [comparison](../tools/check_trained.py) runs four fixed questions in two separate processes with a 40-token output limit. It compares prompt IDs, all generated IDs including stop tokens, and decoded text. It exits with a failure if they diverge. On a Windows x64 CPU with Transformers 5.5.0 and PyTorch 2.11.0, all four cases per model matched, covering 36 generated IDs for SmolLM2 and 28 for Qwen2.5. SmolLM2 repeated the same wrong answer to a French geography question in both runs. These results test agreement on those inputs. They do not measure throughput or large-model capacity.

## Run a small local checkpoint directly

The optional [CPU adapter](../runtime/cpu.py) uses Transformers and PyTorch. The tested configuration used Python 3.14, Transformers 5.5.0, PyTorch 2.11.0 and safetensors 0.7.0. This adapter uses FP32 and targets small checkpoints. A server with suitable hardware is the route for larger models.

For the reproducible example, use the [SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Keep `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` together in a trusted local folder outside the repository. The weights have SHA-256 digest `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. Écrin does not download the files.

```sh
python -m runtime --cpu small ../smol
echo "What is the capital of France?" | python -m runtime --cpu small ../smol --ask small
```

The adapter accepts a single Safetensors weight file up to 1 GiB per checkpoint. It requires a working chat template and an architecture supported by your installed Transformers version. Only use trusted files. Loading uses local files only, with custom model code disabled. The input and up to 96 generated tokens must fit within 2,048 tokens or the model's lower limit. Register multiple folders by repeating `--cpu ID FOLDER`. Only the selected model loads into the engine.

## Check model switching

Choose two distinct model IDs from a trusted local server. Run this from the repository root, substituting your port and IDs.

```sh
python -m runtime --port 8000 --check-switch alpha beta
```

For two local CPU checkpoints, use the same command with two folders instead of a port.

```sh
python -m runtime --cpu alpha ../model-a --cpu beta ../model-b --check-switch alpha beta
```

A CPU run with [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) as A and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) as B returned the following result. The Qwen snapshot also included `generation_config.json`. Its weight file has SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

```json
{"sequence": ["A", "B", "A"], "identity": "separate_files", "truncated": [false, false, false], "repeat_equal": true}
```

The check first looks for both IDs. It then asks “What is the capital of France?” three times, in the order A, B, A. Each call starts a new conversation in the same process. No private prompt is required. The report uses A and B in place of your IDs and omits the answers and file paths.

- `server_reported` means the server returned the requested ID each time. This checks the protocol. A remote claim about which weights ran cannot be independently verified by the client.
- `separate_files` means the CPU adapter opened the selected local folders and the two weight files are distinct on disk. Two copies of identical weights can still be separate files. Use independently identified checkpoints.
- `repeat_equal` compares the two answers from A. The three `truncated` flags indicate length limits. Equal answers do not establish factual accuracy.
- A missing ID in a server response yields `unconfirmed`, a mismatched ID yields `invalid`, an absent model yields `unavailable` and two paths to one weight file yield `same_file`. The process exits with status 1 and identifies the failed step. A normal `--ask` can still return a response without a server ID. In that case the requested ID is labeled with `model_confirmed: false`.

To contribute, include the short JSON result, the runtime version, your operating system and a public description of the model families. Check any diagnostic output for private information before sharing it.

## Switch engines in Python

```python
from runtime.local import Engine

engine = Engine(8000)
print(engine.models())
# Use an exact ID from the list.
result = engine.ask("my-model", "What is the capital of France?")
print(result["answer"])
```

Replace the constructor with `DenseCPU({"my-model": "../smol"})` from `runtime.dense` for the C decoder. Call `engine.close()` in a `finally` block to release the mapped file. To use the Transformers baseline choose `LocalCPU` from `runtime.cpu`. The [synthetic test suite](../tools/check.py) lets contributors investigate expert placement without a trained checkpoint.

## Contribute an adapter

Run `python -m unittest discover -s runtime -v` from the repository root. This needs only Python and loopback sockets. The included test service returns scripted text. A new adapter should pass model selection, success, missing-model and malformed-response tests. Run a second check with a trained model if you have one. State the engine, version, model ID, precision, hardware and whether the answer was correct. Exclude private prompts, access tokens, terminal paths and weight files.
