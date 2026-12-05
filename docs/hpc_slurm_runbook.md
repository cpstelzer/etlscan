# HPC runbook (leo5: Slurm, leo4: SGE)

This project can run cleanly on HPC clusters, but a few path and job-isolation details matter.
The clusters run the same code and the same analysis parameters as the PC; only the
filesystem roots differ (`config/config_hpc.yml`).

## 0) Installing and updating the code on a cluster

- Each cluster uses a clone of this repository at `$SCRATCH/wellscanner/etlscan` (the default
  `REPO_ROOT` of the job scripts). If leo4 and leo5 share `$SCRATCH`, one clone serves both.
  - first time: `git clone https://github.com/cpstelzer/etlscan.git $SCRATCH/wellscanner/etlscan`
  - update: `cd $SCRATCH/wellscanner/etlscan && git pull`
- Do not edit the clone. Changes go to `main` through a pull request and reach the clusters
  with `git pull`. Every job log records the code it ran (`Code version:`, from `git describe`).
- `config/config_hpc.yml` is a variant of `config.yml` (`base_config`) that sets only
  `paths.pipeline_base: "$SCRATCH/wellscanner/basedir"` and `paths.raw_data_root`. The job
  scripts pass it to `run_pipeline.py`. `tests/test_config_hpc_variant.py` checks that it
  changes nothing else.
- Environment: the conda environment `wellscan_env`. Its scikit-learn must be the version the
  Stage-3 model files were saved with (1.6.1 as of Dec 2026, like the PC);
  check with `python -c "import sklearn; print(sklearn.__version__)"`.

## 1) Data placement and job submission
Raw data, i.e., sample directories containing the image series (e.g., 20260212_plate101_well1) are stored in the experiment folders inside wellscanner/ (e.g., size_AS1_S1).

- To prepare the raw data for batch processing use `distribute_parts.sh`. This program splits the folders in a given directory into several “part” folders (e.g., part1–part8)  so each part contains about the same number of folders. It also copies 1_flat_field into every part. If needed, it can undo the split and put the folders back where they were.
- Every part (or other batch folder) needs its `1_flat_field` (or each sample its own). A batch job cannot answer the "Proceed without flat-field correction?" prompt: its stdin is `/dev/null`, so the sample fails at once.
- To submit jobs (each "part" folder a separate job), run the driver script from the folder where the job logs should go (e.g. `$SCRATCH/wellscanner/basedir`). It discovers part1/, part2/, … and submits one job per part:
  - leo5 (Slurm): `$SCRATCH/wellscanner/etlscan/hpc/submit_batch.sh <data_root>`, jobs run `hpc/submit_ws_job.slrm`
  - leo4 (SGE): `$SCRATCH/wellscanner/etlscan/hpc/submit_batch_sge.sh <data_root>`, jobs run `hpc/submit_ws_job.sge`
- A single job takes exactly one argument, `input_dir` (a part*/ directory): `sbatch …/hpc/submit_ws_job.slrm <dir>` or `qsub …/hpc/submit_ws_job.sge <dir>`. It validates the directory, activates the environment, and runs the pipeline on it.
- Resource requests live only in the job scripts (`#SBATCH` / `#$` lines). Memory is counted differently: leo5 limits resident memory (`--mem`, per job), leo4 virtual memory per slot (`h_vmem` × 4 slots). Each job prints its peak at the end (`MaxRSS` from `sstat` / `maxvmem` from `qstat`); size the requests from those values.

## 2) Output placement (important)

`run_pipeline.py` writes outputs relative to `paths.pipeline_base` from your config (required; the former top-level `project_base_dir` key is no longer read):

- per-sample outputs: `<paths.pipeline_base>/data/output/<batch>/<sample>/...`
- batch rollups: `<paths.pipeline_base>/<batch>.csv`, `<batch>_stage3_filtered_good.csv`, etc.

On the clusters `config/config_hpc.yml` sets `paths.pipeline_base` to `$SCRATCH/wellscanner/basedir`, a writable shared filesystem path, so:

- compute nodes can write stage outputs,
- login nodes can read results later,
- you avoid filling small home quotas.

## 3) Stage 3 model artifacts from a separate path

Stage 3 loads model artifacts from `<paths.pipeline_base>/models/`.

RandomForest defaults:
- `rf_fem_classifier.joblib`
- `rf_fem_scaler.joblib`
- `rf_fem_classifier_feature_names.txt` (derived default)

EfficientNet default:
- `efficientnet_b0_best.pt`

If your canonical model/training assets live elsewhere, you currently have two safe options:

1. **Symlink** `<paths.pipeline_base>/models` to your shared model store.
2. **Copy** required model files into `<paths.pipeline_base>/models` before launching jobs.

Also ensure training and inference used compatible feature schemas. For RF mode, Stage 3 aligns data to the persisted feature-name file; missing features are filled with zero, but large schema drift can still hurt predictions.

## 4) Concurrency and reruns

When a stage is selected, the runner deletes and recreates that stage's output folder for each sample before writing new files. Avoid launching two jobs that target the same `paths.pipeline_base + batch + sample`, or they can clobber each other.

Recommended pattern:
- unique batch/date input per job,
- or unique `paths.pipeline_base` per active run,
- or strict scheduler-level mutual exclusion for the same dataset.

## 5) Preflight checklist

Before submitting:

1. The clone is up to date (`git pull`) and the job scripts use `config/config_hpc.yml`.
2. `--input_batch_dir` exists and contains sample subfolders in the expected naming format (`YYYYMMDD_plateX_wellY`), each with its `metadata_log.csv`, plus `1_flat_field`.
3. Stage 3 model artifacts exist under `<paths.pipeline_base>/models` (or symlink resolves), and the environment's scikit-learn matches the version they were saved with.
4. Conda env includes optional dependencies if using EfficientNet (`torch`, `torchvision`, `Pillow`).
5. Job log paths are configured via `#SBATCH --output/--error` (leo5) or `-cwd` (leo4: logs in the submission folder).

## 6) External-background datasets

For non-moving (e.g. fixated) specimens, each well is also recorded without specimens under identical settings, and Stage 1 subtracts that recording instead of a time-shifted frame:

```bash
python scripts/run_pipeline.py --input_batch_dir <experiment_root> --background_source external \
    [--experiment_design <experiment_root>/exp_design.csv] --stages all
```

- `<experiment_root>` holds `fg/` and `bg/` (names from `stage_01_initial_detection.external_background`) with identically named sample folders, each with its `metadata_log.csv`. Outputs and rollups are named after `<experiment_root>`.
- Before any processing, every sample is checked: BG folder present, BG run recorded with the same image-defining settings (exposure, ROI, scan step/pattern/height, start diopter, ...), and, with `--experiment_design`, a design row whose `scan_step_um` matches the metadata. Any problem aborts the run with the full list.
- Flat-field calibration is looked up in `fg/<sample>/1_flat_field` or `fg/1_flat_field` and applied to FG and BG frames alike.
- Stage-2 focus peaks need no separate config for this mode: `config.yml` detects them against each track's own out-of-focus baseline on the brightness-normalised `variance_laplacian_per_intensity` (`stage_02_characterization.focussed_particles.peak_detection`). The former `config/config_external_bg.yml` variant was removed.
- `distribute_parts.sh` does not know this layout: split `fg/` and `bg/` into parts with identical sample sets (each part an experiment root with its own `fg/` and `bg/`).
