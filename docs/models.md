# Connect a local model

Applications call two functions. `models()` lists model IDs, then `ask(id, question)` returns the ID, answer and a truncation flag. The calling application can keep its interface when the model or engine changes. Each call is independent. A model list means the engine advertises an ID. A successful answer is a stronger check.

## Use a server you already run

On a machine with a trusted, local, OpenAI-compatible chat service, substitute your port and a model ID from the first command. The second command reads its question from standard input.

```sh
python -m runtime --port 8000
echo "What is the capital of France?" | python -m runtime --port 8000 --ask my-model
```

The [client](../runtime/local.py) uses the Python standard library. The request goes to `127.0.0.1` on the chosen port. It never follows redirects or consults a proxy. Check the service's own network and logging settings before sending private text. Some third-party servers can fetch a model on demand or forward requests elsewhere. Use an isolated local service with those features disabled for offline work.

- The client checks `GET /v1/models` before each request. It sends a question only if the exact ID is present. If the server exposes a status, the client requires `status.value` to equal `loaded`.
- Use `--loaded` for servers that always publish load state. It excludes rows without that field and filters out non-chat model types.
- The client posts a single user message to `/v1/chat/completions`. It reads the first assistant message's text and ignores tool calls and separate reasoning fields. It expects a non-streaming response.
- A missing model, changed model ID, redirect, failed request or empty answer produces an error. There is no implicit fallback or retry. The client never invokes a load, unload or update endpoint.
- Inputs are limited to 8,192 characters and responses to 1 MiB. The request asks for at most 512 generated tokens. These are client limits, independent of the model's context limit.

## Run a small local checkpoint directly

The optional [CPU adapter](../runtime/cpu.py) uses Transformers and PyTorch. The tested configuration used Python 3.14, Transformers 5.5.0, PyTorch 2.11.0 and safetensors 0.7.0. This adapter uses FP32 and targets small checkpoints. A server with suitable hardware is the route for larger models.

For the reproducible example, use the [SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Keep `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` together in a trusted local folder outside the repository. The weights have SHA-256 digest `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. Écrin does not download the files.

```sh
python -m runtime --cpu small ../smol
echo "What is the capital of France?" | python -m runtime --cpu small ../smol --ask small
```

The adapter accepts a single Safetensors weight file up to 1 GiB per checkpoint. It requires a working chat template and an architecture supported by your installed Transformers version. Only use trusted files. Loading uses local files only, with custom model code disabled. The input and up to 96 generated tokens must fit within 2,048 tokens or the model's lower limit. Register multiple folders by repeating `--cpu ID FOLDER`. Only the selected model loads into the engine.

## Switch engines in Python

```python
from runtime.local import Engine

engine = Engine(8000)
print(engine.models())
# Use an exact ID from the list.
result = engine.ask("my-model", "What is the capital of France?")
print(result["answer"])
```

Replace the constructor with `LocalCPU({"my-model": "../smol"})` from `runtime.cpu` to use the small CPU example. Neither adapter runs the experimental C decoder. Its separate [test suite](../tools/check.py) lets contributors investigate expert placement without a trained checkpoint.

## Contribute an adapter

Run `python -m unittest discover -s runtime -v` from the repository root. This needs only Python and loopback sockets. The included test service returns scripted text. A new adapter should pass model selection, success, missing-model and malformed-response tests. Run a second check with a trained model if you have one. State the engine, version, model ID, precision, hardware and whether the answer was correct. Exclude private prompts, access tokens, terminal paths and weight files.
