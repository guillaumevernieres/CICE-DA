# Cycled sea-ice DA

Each 6-h DA window is a chain of slurm jobs, each within the debug queue's 30 min:
prep (one task) -> calib (first cycle only) -> var (NODES x NTASKS). Each job submits the next
step when it succeeds, and var the next cycle's prep, up to EDATE, and this cycle's post (one
task, the figures). There is no forecast job: the
var's final evaluation runs the model from the analysis across the window, and the model writes
the restart at the window end (`model."output restart"`), which is the next background.

```bash
cp workflow/config.sh my_exp.sh          # edit EXPNAME, SDATE, EDATE, DA_CONFIG, ...
workflow/launch.sh my_exp.sh             # submits SDATE; prints the job id
workflow/launch.sh my_exp.sh 2026042218 var  # resume at a cycle and step after a failure
```

## Cycles
Cycle c is one of 00, 06, 12 and 18Z. Its window is [c-3h, c+3h], centred on c as in the ops
cycles, and its obs are the source's `obs/gdas.t<HH>z.<type>.nc` of cycle c.

| | source |
|---|---|
| background at c-3h | the previous cycle's var: `<EXPDIR>/<c-6h>/fcst/<c-3h>.cice_model.res.nc`; the first cycle (SDATE): the source's `gdas.<c-6h>/model/ice/restart` |
| forcing | the source's 3-hourly ice history of cycle c-6h: `inst.f003/f006/f009` (c-3h, c, c+3h) |
| ice_in, MOM restart (vertical geometry, freezing margin) | cycle c-6h of the source |

The steps (`cycle.sbatch`):
1. prep: stages the cycle (`stage_cycle.py`): obs copies, forcing links, `background.yaml`;
   writes the var case with `test/tools/make_var_case.py` (3D-FGAT, `DA_CONFIG` balance or
   diffusion); copies the diffusion calibration from `<EXPDIR>/static/<DA_CONFIG>/`;
   calib (only when that file does not exist yet): `ice_var.x errortoolbox`, saved there;
2. var: runs `ice_var.x var`, with the analysis at c-3h. Every model run writes
   `<EXPDIR>/<c>/fcst/<c+3h>.cice_model.res.nc`; the last, the final evaluation's forecast from
   the analysis, is the next background;
   appends a line to `<EXPDIR>/cycles.txt` (n, O-B, O-A, Jo/n per outer loop for each obs space)
   and submits the next cycle.

4. post: figures in `<EXPDIR>/figures/`: `<cycle>/fields_{north,south}.png`, the analysis and
   the increment (analysis - background) of aice, vice and vsno (CICE's ice and snow volumes per
   unit area, m)
   (`plot_cycle_fields.py`); `innovations_timeseries.png`, `innovations_hist.png` and
   `innovations.txt`, the innovations y - H(x) of every outer loop of all the cycles so far in 2-h
   bins, against the source experiment's O-B and O-A at the same obs (`plot_innovations.py`).

Job logs: `<EXPDIR>/logs/<cycle>.<step>.<jobid>.log`. Logs of each step: `<EXPDIR>/<cycle>/` and
`<EXPDIR>/<cycle>/var/`.
