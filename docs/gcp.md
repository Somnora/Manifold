# Google Cloud on Manifold

Launch Google's GPU machines (Compute Engine) with the same guards, the same
jobs, and the same teardown safety as Lambda. Same door, second cloud.

## Sign in - no API key

Manifold never takes a Google key. It uses the sign-in of Google's own
[`gcloud` program](https://cloud.google.com/sdk/docs/install) (Application
Default Credentials), on the computer that Manifold runs on. With `gcloud`
installed, press **Sign in to Google** under Settings, **Google Cloud
Configuration**. It runs the second of these commands for you, which is the one
that Manifold needs:

```bash
gcloud auth login                          # the CLI itself
gcloud auth application-default login      # ADC - what Manifold's SDK uses
```

Both open a browser OAuth into your Google account. Tokens live under
`~/.config/gcloud/`, are revocable from your account page, and expire on
Google's schedule, often after a few weeks. Manifold says so then and shows the
same button beside the message; it needs no restart afterwards. A computer without a browser can use a
service account's JSON file instead.

Then tell Manifold which project pays: in the guide of the first start, or
under Settings, **Google Cloud Configuration**. Only the project ID is needed;
the default zone and the path of a service account's file are optional. The
launch form, the deploy wizard and the Storage page propose that zone when it has
the chosen GPU.
Manifold asks Google at once and says what is still missing: the login, a
billing account, or Compute Engine itself, which a new project has to switch on
once. A project with OS Login switched on cannot be used: its machines ignore the
SSH key that Manifold logs in with. A project without the network called `default`,
or whose firewall lets nobody in over SSH (TCP port 22), is named as well: Google
makes both with a new project, and some companies take them away. The message links
the page of Google's console for each of these. The project is saved in `.env` as `GCP_PROJECT_ID`, `GCP_DEFAULT_ZONE` and
`GOOGLE_APPLICATION_CREDENTIALS`. You can change to **another** project at any
time. Manifold sees only the project in use, so it names the machines it started
in the one before, and asks, before it saves the change. Data volumes stay in the
project they were made in and go on costing money there.

Anything launched bills that project - which is exactly how GCP credits
get used.

## The quota reality, up front

Fresh GCP projects hold **zero GPU quota** - every quota ("NVIDIA L4 GPUs",
"NVIDIA T4 GPUs", "GPUs (all regions)" and so on in Google's console) starts at 0,
and a launch against zero quota fails no matter what any tool does. This
is the single most common reason a first GCP GPU launch fails, so
Manifold shows your quota on the launch form BEFORE the click, and the
refusal after a click links the exact console page and metric to request.
Small requests are usually approved in minutes to hours.

## What is live and what is a label

Zone availability is live: the catalog intersects Manifold's curated
shelf (T4 at ~$0.54/hr through 8x H100) with Google's own
acceleratorTypes listing at request time. Prices are NOT live: they are
dated on-demand list prices, and every entry carries that label - your bill
is Google's meter.

Google asks more in some regions, up to 1.6 times the price of us-central1.
For the T4 and L4 machines Manifold has the price of each region: the launch
form shows it for the chosen zone, and the budget, `policy.yaml` and the spend
log count it. For the A100 and H100 machines Google's page names us-central1
alone, so that price is counted everywhere, and the form says so.

## Data volumes: a persistent home for a GCP box

Without one, a GCP instance has only its own disk: everything on it dies with the
box (termination's data-rescue can still download files to your machine, but
that is a net, not a home). A **data volume** is a Compute Engine Persistent
Disk that Manifold creates, attaches, and mounts at `/lambda/nfs/<name>` -
the same path a Lambda filesystem lands on, so jobs, `{persistent}` template
mounts, `sync_outputs`, the Files browser and relative paths all work
identically.

Create one on the Storage page (name, zone, size), or in the launch form for
the zone that is chosen there. Then pick it as the volume on the launch form, in the Models page's deploy wizard, or on the Jobs
page for a job with a machine of its own; the zone follows it. Agents can read the list with the MCP tool
`list_volumes` and pass a name as `launch_gpu`'s `filesystem`; creating and
deleting is deliberately a human action.

### A volume is ZONAL, and that is the trap

A Persistent Disk lives in one zone and can only attach to an instance in
that same zone. GPU capacity varies by zone - `us-central1-a` may have L4s
today and `us-central1-b` may not - so **it is possible to end up with your
data in a zone where the GPU you want is unavailable**. When that happens
Manifold refuses rather than quietly moving the zone and launching without
your data; the launch form says which GPU is missing where, and the choice
of what to change is yours.

There is no resize and no snapshot in this version. Snapshot-and-restore
into another zone is the standard escape hatch and is not built here; today
the ways out are copying the data off over the instance, or creating a
second volume in the zone you want.

### What it costs

A volume bills for its **provisioned** size from the moment it exists,
attached or not - unlike a Lambda filesystem, which bills for what it
holds. Manifold shows Google's dated list price per volume and does not
pretend to meter it. A volume you stopped using is a volume still billing:
delete it.

Manifold never reports a `bytes_used` for a volume, anywhere. Nothing
outside the instance can read a detached disk, and a `0` there would claim
it is empty. What it does say, on the Storage page and before you delete one,
is what it saw while a machine had the volume: how much was in use, and what it
saved there from machines that have ended, each with its day. To see the files
themselves, launch a box with it attached and use the Files panel.

### A machine that was turned off

`sudo shutdown` on a Google machine turns it off and does not delete it. The
GPU costs nothing then, but the 200 GB system disk still does (about $20 a
month), with your files on it. Manifold says so in the bell, and the Machines
page keeps the machine until it is deleted. To get the files, start it in the
Google Cloud console: Manifold connects to it again by itself. To be done with
it, use Terminate in Manifold and not a shutdown.

### Every way a volume can refuse, and what it means

Manifold would rather fail a launch than come up with a path that looks
persistent and is not. These are the refusals you can actually hit:

- **"attached to \<instance\>"** - a disk attaches to one instance at a
  time. Terminate the holder (Manifold saves its files first, and the volume
  survives) and launch again. If Google reports that instance as *stopped*
  rather than deleted, it still holds its disks: delete it, or detach the
  disk in the console.
- **"Zone mismatch"** - the volume is in another zone. Launch there, or go
  without it.
- **"already holds a filesystem that Manifold has no record of writing"** -
  the disk was formatted outside Manifold, or this install's database is not
  the one that created it. Manifold will not mount it (a job pointed at
  someone else's data corrupts it) and will not format it (that destroys
  it). Attaching pre-existing disks is not supported.
- **"recorded as formatted ... but the disk holds no filesystem"** - a
  format was interrupted. Manifold records the format *before* it runs it,
  precisely so this state is detectable, and it refuses to run mkfs twice.
  Because that record is written once, *Manifold* never mounted the volume
  and so never wrote to it; it cannot speak for anything done to the disk
  outside Manifold. If its records are the whole story, delete it and create
  another.
- **"already exists with files in it and nothing mounted there"** -
  something wrote to `/lambda/nfs/<name>` while the volume was not mounted.
  Mounting would hide those files, and they are evidence. Look at them on
  the instance first.
- **"is not a mounted filesystem"** on a job, a sync, an upload or a file
  listing - the box is up but the volume is not mounted (still coming up, or
  a repair failed). The job did not run and nothing was written; nothing is
  lost. Manifold refuses every write *it* issues to that path rather than
  letting it land on the boot disk, which is deleted with the instance. The
  exception is `run_command` / `run_detached` / a terminal, which run your
  own shell line verbatim: a command you type there can still write to an
  unmounted path.

### What it is not

A volume is not a "filesystem" anywhere in Manifold: it does not appear
under `/filesystems`, it does not back the Storage page's file browser, and
it never carries a size-used it cannot know. Those are all things a Lambda
filesystem can answer and a Persistent Disk cannot, and giving a volume a
plausible-looking value for them would be worse than not showing it.

## Honest limits, v1

- **One volume per instance**, and only on GCP - `extra_filesystems` is
  refused there. A Persistent Disk attaches to one machine at a time.
- **No resize, no snapshots, no attaching a disk Manifold did not create.**
- **The volume is not in `/etc/fstab`.** Manifold re-mounts it if it finds
  an active box with it unmounted; it never formats on that path.
- **Boot installs the NVIDIA driver.** GCE Ubuntu images ship none, so
  first boot takes several extra minutes; the GPU-readiness probe holds
  jobs until a container can actually see the card.
- **The machine runs Ubuntu 22.04, and 24.04 once Google takes 22.04 away**
  (April 2027). Jobs run in containers and notice nothing. A script of yours
  that calls `pip install` on the machine itself needs a virtual environment
  on 24.04: `python3 -m venv ~/env`, then `~/env/bin/pip install ...`.
- **TPUs are not modelled at all.** TPU VMs are a different API and a
  different execution model (no CUDA, no `docker --gpus`; JAX/XLA); they
  would be their own template family, not a catalog entry.
- Manifold only ever sees machines it launched (label `manifold=true`).
  Your other VMs are invisible to every sweep and untouchable by
  terminate.
