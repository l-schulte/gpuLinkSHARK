# gpuLinkSHARK

Link commits to issues and pull requests for smartSHARK with a System One decision model, by default [Clef](https://huggingface.co/Cloudflare/clef-flash).

gpuLinkSHARK extracts the numbers from each commit message, keeps those that exist as an issue or pull request in the project's issue systems (`123` matches both the GitHub issue `123` and the JIRA issue `ABC-123`), and asks the model for the probability that the number really refers to it. Candidates with a probability of at least `--threshold` are stored in `linked_issue_ids` of the `commit` collection; all candidates are stored with their probabilities in the `gpu_link_result` collection.

## Requirements
- Python 3.10+ with the dependencies from `pyproject.toml` (including pycoSHARK >= 2.1.0)
- Model server with the `/v1/systemone` endpoint (`sglang serve`)
- GPU with 24 GiB memory for the default model `Cloudflare/clef-flash` (9B)

On the SLURM cluster:
- Apptainer
- Internet access
- MongoDB reachable from the GPU nodes
- `/shared/$USER/hf_cache` for the model weights
- `/shared/$USER/.hf_token` with a Hugging Face token (optional)

## Install
pycoSHARK is not on PyPI and has to be installed first; the revision we use is in the `Containerfile`.
```bash
python -m venv .
source bin/activate
pip install "pycoshark @ git+https://github.com/smartshark/pycoSHARK.git@<ref>"
pip install .
```

## Run tests
The tests need neither a MongoDB nor a GPU.
```bash
python -m unittest discover -s tests -v
```

## Build smartSHARK plugin bundle for serverSHARK
```bash
cd plugin_packaging
./build_plugin.sh
```

On the cluster, `install.sh` builds the Apptainer images and `execute.sh` starts the model server and links the commits of one project. The SLURM defaults are in `plugin_packaging/info.json`. Set `PYCOSHARK_DEV` to a pycoSHARK checkout to use it instead of the installed version.

A standalone image can be built with the `Containerfile`; pass `--build-arg PYCOSHARK_SPEC="git+https://github.com/<user>/pycoSHARK.git@<ref>"` to use another pycoSHARK version. The image does not contain the model server.

## Execution for smartSHARK
gpuLinkSHARK needs the commits collected by vcsSHARK and the issues collected by issueSHARK. With a running model server:
```bash
python -m gpulinkshark.main -U $DBUSER -P $DBPASS -H $DBHOST -p $DBPORT -DB $DBNAME -a $AUTHENTICATION_DB --project-name $PROJECT_NAME --endpoint-url http://127.0.0.1:30000/v1/systemone
```

`--model` takes the model as `<name>@<Hugging Face commit>` (default `Cloudflare/clef-flash@22b75507981345858dd152fbd9a6f8c0c4068b0a`); the commit pins the weights, so that all projects are linked with the same version. It can be any model the server answers `/v1/systemone` requests for. `--threshold` (default `0.7`) sets the minimum probability for a link. `--limit` processes only the given number of commits. `--dry-run` logs the links without writing to the MongoDB; with `--dry-run-jsonl` the decisions are also written to a file. `--help` lists all arguments.

`--push-to-slurm` submits the run as a SLURM job without serverSHARK. Run it from a checkout or the container; `--slurm-ssh-host` is needed if `sbatch` is not available on the host, and the MongoDB host must not be `localhost`:
```bash
python -m gpulinkshark.main -U $DBUSER -P $DBPASS -H $DBHOST -p $DBPORT -DB $DBNAME -a $AUTHENTICATION_DB --project-name $PROJECT_NAME --push-to-slurm --slurm-partition gpu --slurm-ssh-host $LOGIN_NODE
```

The job builds `gpulinkshark.sif` in `/shared/$USER/gpulinkshark_slurm` only if it does not exist. Pass `--slurm-rebuild` after updating gpuLinkSHARK, otherwise the old image is used.

`linked_issue_ids` is overwritten for every processed commit, also with an empty list, so links from earlier runs or other plugins (e.g. linkSHARK) are lost. The `gpu_link_result` document of a commit is replaced as well, and deleted if the commit no longer has candidates.

issueSHARK creates a new issue system on every run. gpuLinkSHARK uses the latest one of each URL; a project may have several, e.g. GitHub and JIRA. Their candidates are sent to the model in one request per commit, so that it can tell `123` and `ABC-123` apart. `gpu_link_result` documents of older issue systems are kept.

Data that does not match the expectations raises an error instead of being skipped: the project must have exactly one VCS system, which must be on GitHub, every commit needs a message, every issue system needs a `type` (`github`, `jira` or `bugzilla`, set by issueSHARK since 3.0.1), and issue IDs must end with a number and be unique within the project's issue systems.

## License
gpuLinkSHARK is licensed under the Apache License 2.0 (`LICENSE`).
