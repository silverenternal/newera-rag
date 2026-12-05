# NewEra RAG

NewEra RAG provides local retrieval against authorized, versioned source snapshots. The HTTP service submits queries, publishes results, and rechecks authorization when clients read excerpts and source evidence. The Python namespace remains `newera` for compatibility with existing clients such as Model Maven.

This repository contains the retrieval and governance runtime, its packaging tools, and default policy templates. Its initial registry is empty. Bring your own authorized sources, model weights, indexes, and runtime state.

## Install and initialize

Clone this repository and install with Python 3.11 or newer in a dedicated environment. The original NewEra distribution shares the same Python namespace, so give the standalone distribution its own environment.

```sh
git clone https://github.com/silverenternal/newera-rag.git
cd newera-rag
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[governance-rag,governance-web]'
newera-governance --workspace "$PWD" doctor --profile web
newera-governance --workspace "$PWD" init
newera-governance --workspace "$PWD" --help
```

Use the CLI to prepare a scoped snapshot and its indexes. For an existing installation, rebuild or republish the snapshot against the standalone implementation and update the client's snapshot pin. Implementation hashes can differ after extraction. Optional graph export accepts a separate kgraph checkout through `--kgraph`.

Start the HTTP service using your prepared snapshot, private artifact directory and owner-only token file. Pass the GPU name expected by your scoped index runtime. The service binds to loopback.

```sh
newera-governance-http --workspace "$PWD" \
  --snapshot /absolute/path/to/snapshot.json \
  --artifact-dir /absolute/private/artifacts \
  --token-file /absolute/private/token \
  --expected-gpu-name 'GPU name' --port 8765
```

In Model Maven, set `MODEL_MAVEN_NEWERA_CONFIG` to an absolute path to a JSON file containing `endpoint` (for example `http://127.0.0.1:8765`), `token_file`, and `expected_snapshot_id`. **Test NewEra connection** checks the same authorized query and publication-read path used for repairs.

A wheel installation can instead use installed-runtime mode. Set `NEWERA_RUNTIME_RESOURCE_ROOT` to the wheel's site-packages directory, `NEWERA_RUNTIME_DATA_ROOT` to a private writable directory, and `NEWERA_RUNTIME_REGISTRY_PATH` and `NEWERA_RUNTIME_ACCESS_POLICY_PATH` to your active JSON files. The distribution bundles templates under `newera/nlp_flow/components/research/training/data/governance/resources/templates`.

No code license has been declared for this extracted repository.
