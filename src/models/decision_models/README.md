# Decision models

Decision models take a state and a schema of typed questions, and return a probability for every allowed option of every question in a single forward pass. There is no text generation and nothing to parse out of a reply.

## Clef

* Model cards:
  * https://huggingface.co/Cloudflare/clef
  * https://huggingface.co/Cloudflare/clef-flash
* Model license: Apache 2.0 License

Clef and Clef-Flash are Apache-2.0 multimodal decision models from Cloudflare, post-trained from Qwen3.8-27B and Qwen3.5-9B. Unlike the CoPE models, a Clef model does not generate text: it takes a state and a schema of typed questions (`noul`, `choice`, `score`) and returns a probability for every allowed option of every question in a single forward pass. Both read text, JSON or images.

One model-server serves either Clef or Clef-Flash since they have the same files, loader and API, and only the backbone differs. Point `MODEL_PATH` at the weights and set `MODEL_NAME` to match.

> [!NOTE]
> A Clef release is a Qwen backbone plus a separate joint schema head (`joint_head.safetensors`), loaded by a vendor [joint_schema_model.py](https://huggingface.co/Cloudflare/clef-flash/blob/41318bf2106d135c7a92da745fec4b255279b4de/joint_schema_model.py) that ships with the weights. vLLM serves backbones and has no concept of a scoring head attached to one. So this model-server splits the work: vLLM runs the backbone as a pooling model (`convert="embed"`, task `token_embed`) and returns the last hidden state of every token, and the vendor head runs on those hidden states in torch on the same GPU. The vendor module also builds the prompt (`encode_record`) and formats the answers (`systemone_answer`); this server follows the vendor `systemone` and replaces only the backbone call. The module is imported from the model directory at load time, so this server runs vendor code in the server process. For more details see [RFC for a decision endpoint in vLLM](https://github.com/vllm-project/vllm/issues/59365).

### How to run locally

Requires at least ~20 GiB of free GPU VRAM (BF16 weights) for clef-flash; the 27B clef backbone needs roughly 55 GiB. Preferred host: `ml-lab1002` (AMD Instinct MI210, 64 GiB VRAM). vLLM takes `GPU_MEMORY_UTILIZATION` (default `0.85`) of the GPU memory at start and fails if that much is not free, so lower it on a shared GPU, for example `-e GPU_MEMORY_UTILIZATION=0.5`.

```bash
docker run --rm -it \
  --network host \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add 105 \
  -e HIP_VISIBLE_DEVICES=0 \
  -e MODEL_NAME="clef-flash" \
  -e MODEL_PATH="/mnt/models" \
  -e http_proxy="http://webproxy:8080" \
  -e https_proxy="http://webproxy:8080" \
  -v /path/to/clef-flash:/mnt/models \
  -v $(pwd):/srv/app \
  docker-registry.wikimedia.org/ml/amd-vllm032:gfx90agfx942rocm7.2.3pytorch2.13.0flash-attn2.8.3aiter0.1.24.post1vllm0.32.0-1 \
  bash
```

Inside the container:

```bash
cd /srv/app/src/models/decision_models/clef
pip install -r requirements.txt
python3 model.py
```

Query from another terminal:

```bash
curl -s localhost:8080/v1/models/clef-flash:predict -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Edit replaced the article lead with promotional language.",
    "questions": {
      "revert": {"type": "noul", "instructions": "Should this edit be reverted?"},
      "severity": {"type": "score", "criteria": ["Minor", "Moderate", "Severe"]}
    }
  }'
```

Expected response, from clef-flash on `ml-lab1002`. The scores and probabilities can differ by about 0.01 between GPUs and vLLM versions; `input_tokens` should match exactly:

```json
{
  "model": "clef-flash",
  "answers": {
    "revert": {"type":"noul", "noul":0.9305},
    "severity": {
      "type":"score", "score":1.4308, "confidence":0.5324,
      "legend": {"0":"Minor", "1":"Moderate", "2":"Severe"},
      "probabilities": {"0":0.1016, "1":0.3659, "2":0.5324}
    }
  },
  "usage": {"input_tokens":228, "output_tokens":0}
}
```
