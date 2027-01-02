# Custom job templates

A template turns a workflow into a one-click job: a Docker image, a command
with `{{parameter}}` placeholders, and a parameter schema that becomes a
form on the Jobs page. Manifold ships more than twenty; this page is about
writing your own, by hand or by having an agent write one for you.

The point is self-sufficiency. The first time you do something new (say,
turning 2D concept art into 3D renders), do it WITH an agent: give it the
goal, let it work on the instance, iterate until the pipeline is right.
Then have it save the working pipeline as a template. From that day on it
is a form on the Jobs page: no agent, no tokens, no re-explaining. The
agent is scaffolding, not a dependency.

## Where they live

- The dashboard: **Jobs → Custom templates → New template.** A YAML editor
  with validation on save; errors come back verbatim.
- From a job that is there: choose it on the Jobs page and press **Make my own
  copy** below its form. The editor opens with its YAML under a new name, and
  what you filled in stands there as the defaults. Its line `based_on:` names the
  original, and Manifold treats the copy like it: models to start with, what to do
  next, how many GPUs it needs, which engine answers. Take the line out when you
  turn the job into something else.
- An agent: the MCP tool `save_template(yaml_text)`. A good prompt:
  "We proved this pipeline works. Save it as a Manifold template named
  `sketch-to-3d`, parameterizing the input directory and the resolution."
  For a job that is nearly right, "Make my own copy of `whisper-batch` that
  writes a plain .txt as well" is enough: `save_template(copy_of="whisper-batch")`
  shows the agent its YAML, and with `changes` it says only which places are
  different.
- On disk: one YAML file per template in `custom-templates/` under the data
  dir (next to `manifold.db`). They are files, not database rows: back
  them up, commit them to your own repo, share them.

Saved templates are live immediately (no restart), appear on the Jobs
page under "Your own templates", and work with every existing mechanism: parameter
validation at enqueue, a GPU only for one job, the cost estimate, Autopilot's
`run_job`, image preflight. A custom template with the same name as a
bundled one overrides it; deleting the custom copy restores the original.

## The format

```yaml
name: sketch-to-3d
description: Turn 2D concept images into 3D mesh renders.
image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime
# {{placeholders}} are filled from the parameter form and shell-quoted.
# The bash -c '...' argv0 pattern keeps $vars for the CONTAINER shell.
command: >-
  bash -c 'python /scripts/render.py --in /images --out /out
  --resolution {{resolution}} --style {{style}}' argv0
parameters:
  - name: input_dir
    type: string            # string | integer | number | boolean
    description: Directory of source images under the filesystem
    # no default = required
  - name: resolution
    type: integer
    description: Output resolution
    default: 512
    min: 64                 # max: works the same way
  - name: style
    type: string
    description: How it is drawn
    default: clay
    choices: [clay, wireframe]
volumes:
  # Your own script: put render.py into scripts/ on the filesystem.
  - host: "{persistent}/scripts"
    container: /scripts
    read_only: true
  # {persistent} expands to /lambda/nfs/<your filesystem> at dispatch.
  - host: "{persistent}/{{input_dir}}"
    container: /images
    read_only: true
  - host: "{persistent}/renders"
    container: /out
  # Downloads stay on the machine's own disk, for the next job there.
  - host: /workspace/ephemeral/hf-cache
    container: /cache
env:
  HF_HOME: /cache
gpu:
  min_vram_gib: 24
```

`min`, `max` and `choices` say which values a parameter takes. Any other one is
refused when the job is queued, before a machine is launched for it, and the
form on the Jobs page shows a list to choose from. Without them a wrong value is
only found by your script, on a machine that you pay for. With `or_repo: true`
beside its `choices` a parameter also takes any HuggingFace repo (`owner/name`).

A parameter called `model_id` takes the name of a model (`Qwen/Qwen3.5-4B`) or a
folder. In the form a pasted link becomes that name; over the API a link is
refused, and the refusal says the name to write.

`min_vram_gib` is compared when a machine is launched only for this job: one
with less GPU memory is refused before it costs anything. The memory of all its
GPUs counts together. On a machine that you launched yourself the job runs
anyway.

Before a machine is launched for a job, Manifold asks the registry whether the
image can be downloaded without a login. If not, the job ends there and costs
nothing. A private image works on a machine that is already running, once you
have logged in there with `docker login`.

If the image is not made for ARM processors, add `x86_only: true`. The job
then never starts on a GH200, where it would end with "exec format error".

An image also has code only for some GPU generations. PyTorch built with CUDA 13
has none for a V100, and one built with CUDA 12.6 or older none for a B200 or an
RTX PRO 6000. The job ends there with "no kernel image is available". Name what it
does not run on, and it is refused before a machine is launched for it:

```yaml
gpu:
  min_vram_gib: 24
  not_for: [volta]          # volta, turing, ampere, ada, hopper, blackwell
```

A batch job that asks a model served on its own machine (`network: host`)
can wait for it in the queue, instead of starting while the model is still
loading:

```yaml
needs_model:
  port: port                # the integer parameter with the model's port
  unless: api_base_url      # optional: not when this parameter has a value
```

`needs_files` names what has to be on the filesystem. The machine is asked
before the image is downloaded, and a job without its files ends at once and
says what is in that folder instead. A path whose parameter is empty is not
needed, and the ending may be left out. One that ends with a slash is a folder:

```yaml
needs_files:
  - "{persistent}/scripts/render.py"
  - "{persistent}/{{input_dir}}/"
```

A path that ends with a parameter gives its field in the job form buttons to
choose a file from your computer, or files and a whole folder. They are sent
with the job and put there before it starts, also on a machine that Manifold
launches for it. A file or folder that has the name already is kept as
`<name>-before-<time>`. A run that you repeat from its record starts only when
the file is still there and unchanged; what is in a folder is not compared.

The way back needs nothing in the template. **Copy its results to this computer**
in the form copies every file that changed since the job began, in the folders of
the filesystem that the template can write to. Models in `cache/` are left out.
`results_max_gb` and `results_max_minutes` in config.yaml bound it. The job's
card shows the folder in Finder, or in what your computer has for that.

A parameter whose value is a path inside a `read_only` mount of the
filesystem is looked for without being named here. If one of the files is a
YAML config, what it names in those mounts is looked for too.

## The rules (same jail as the bundled set)

Custom templates get no powers a bundled template lacks. The loader
enforces, at save time:

- **Mounts** only under `{persistent}` or `/workspace/ephemeral`. A
  template asking for `/etc` or `/home` is rejected, whoever wrote it.
- **Every container** gets the machine's GPUs, up to 32 GB of shared memory
  (`/dev/shm`, for data loaders and models on several GPUs), and
  `PYTHONUNBUFFERED=1`, so that what a script prints is in the log at once.
  It also gets `DO_NOT_TRACK=1`: vLLM, axolotl and Hugging Face's libraries
  then do not report to their makers what you run.
- **Ports**, if declared, are always published on the instance's loopback.
  Nothing a template says can open a public listener. The one exception to
  publishing is `network: mesh` (below): there the container shares a
  cluster node's network, and the node's host firewall is what confines
  it.
- **Placeholders** must all be declared parameters, and every substituted
  value is shell-quoted at dispatch. Inside a quoted string that cannot be
  done, so a value there may hold only letters, digits and `_ @ % + = : , . / -`.
  To take any text, write the placeholder outside the quotes and read it as an
  argument: `bash -c 'echo "$1"' argv0 {{text}}`.
- **Unknown keys** are refused, with the list of known ones: a template that
  says `mounts:` instead of `volumes:` would run without them. In a file that
  you put into the folder yourself they are a warning on the Jobs page.
- **Values that would count as something else** are refused in the same way,
  with what to write instead: `KEY: true` in `env` would arrive as `True` and
  `012` as `10` (put both in quotes), `command` is one text and not a list, and
  a parameter's default has to fit its type and its own `min`, `max` and `choices`.
  Docker Compose's short forms (`"./data:/data"`, `"8000:8000"`) are not
  understood; the refusal shows how the entry is written here.

Budget, concurrency, and the termination data rescue apply to jobs from
custom templates exactly as to everything else.

## Serving fields (Phase 114)

A model server declares a few more things:

```yaml
role: server              # server | batch; default: server if ports, else batch
secret_env: [HF_TOKEN]    # an allowlisted name; HF_TOKEN's value comes from the backend .env
parameters:
  - {name: port, type: integer, description: API port, default: 8080}
ports:
  # A port can follow an integer parameter. It must resolve to 1024-65535
  # and is still published only on 127.0.0.1.
  - host: "{{port}}"
    container: "{{port}}"
volumes:
  # Lets the server run on a box with no filesystem: the cache lands in
  # /workspace/ephemeral instead (only for {persistent}/cache/... mounts).
  - host: "{persistent}/cache/huggingface"
    container: /root/.cache/huggingface
    fallback_ephemeral: true
  # Left out entirely on a box with no filesystem (read-only mounts only).
  - host: "{persistent}/models"
    container: /data/models
    read_only: true
    optional_persistent: true
```

- **role**: a server runs beside batch jobs and is judged by the idle
  sweep on use, not pinned. Declare it for a server that publishes no port
  (a Ray head), which `ports:` alone cannot reveal.
- **Ports**: two servers can share one instance when their ports differ and
  the GPUs have room for both. A job that names a box and a port it already
  serves is refused at submission; one that names no box waits until that
  server is stopped.
- **secret_env**: only names on an allowlist: `HF_TOKEN`, whose value
  comes from the backend `.env`, and `RAY_AUTH_TOKEN`, which the backend
  makes fresh for each cluster group run and never reads from `.env`.
  Saving a template that declares one takes the admin role. The token
  travels in a private (0600) file that is deleted as soon as the
  container starts. It never appears in the template, the job record, the
  run capsule, the docker command or the logs. Setting `HF_TOKEN` under
  `env:` is refused.
- **No filesystem**: a template runs on a scratch-only box only when every
  `{persistent}` mount declares `fallback_ephemeral` or
  `optional_persistent`. The job is marked `storage_mode: ephemeral_cache`
  and its log says the downloaded weights die with the instance. On a box
  WITH a filesystem nothing changes: the mount must be proven before the
  job runs.

## Running across a cluster's nodes (Phase 118)

A template that runs one program across every node of a multi-node
cluster (the bundled `vllm-cluster`, `sglang-cluster`, `ray-cluster` and
`deepspeed-cluster`) declares `network: mesh` and a `cluster` block naming
which of its parameters the backend fills in for each node:

```yaml
network: mesh
cluster:
  rank: node_rank              # required; must default to 0
  node_count: nnodes           # must default to 1
  mesh_ip: mesh_ip             # this node's mesh address
  head_mesh_ip: head_mesh_ip   # node 0's mesh address
  mesh_interface: mesh_iface   # wg-manifold or tailscale0
  role: role                   # must default to "head"
  allow_rdma: allow_rdma_fabric   # optional: a boolean the caller sets
```

- **Who may save one:** an admin. Its command runs with the host's network
  stack on a cluster node.
- **Run as a group only.** `POST /clusters/<id>/serve` and `POST
  /clusters/<id>/jobs` (MCP `serve_on_cluster`, `run_on_cluster`) start
  one member per node, together. The per-node values come from the
  cluster's proven mesh, and a caller who sets one is refused.
- **Host networking for group members only**, on a node of a cluster whose
  mesh is ready; the ports are then not published (the server binds
  127.0.0.1 itself). From the public network the node's host firewall
  admits SSH and the mesh's UDP port, plus replies to the node's own
  connections and the ICMP and DHCP control traffic DECISIONS.md lists
  ("the mesh comes up behind a host firewall"). The same template queued on
  its own runs on one machine, bridged and published on 127.0.0.1 as
  usual, and its cluster parameters must keep their one-machine values.
- **Only rank 0 serves the declared ports.** The other ranks hold none.

## Tips

- Put model caches in `/workspace/ephemeral` (fast, free, dies with the
  box) and results under `{persistent}` (survives). Both need a line under
  `volumes`: what a job writes anywhere else is gone when its container ends.
- Prefer parameters over hardcoded values: a parameterized template
  serves every future variation of the task.
- Test with the cheapest GPU that fits, then let the right-size hint
  on the Activity page (Spend) tell you if you over-provisioned.
