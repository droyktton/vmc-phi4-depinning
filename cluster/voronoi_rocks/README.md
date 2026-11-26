# Voronoi runs on rocks (koltona@10.73.25.223)

Scripts and job lists exactly as run, November 2026. On rocks they live in `~/Codigos/voronoi`
(`build_*.sh` there, the rest in `data/hdD/`, where the run directories and outputs are). Never use compute-6-3.

| file | what |
|---|---|
| `build_c2.sh`, `build_c2b.sh` | c = 2 binaries, Δ = 0.3, 0.2, 0.1, 0.05 and 0.5, 0.8 |
| `build_c8.sh` | c = 8, abandoned: the wall never relaxes at h = 0 (not even with MAXSWEEPS = 4e7). The c = 4 binaries were built by hand with `make CEL=4.0 FLAGS="... -DMAXSWEEPS=20000000"` |
| `hdD/run_worker*.sh` + `hdD/jobs*.txt` | queues with atomic claims (`mkdir .claim*_<seed>`), one worker per GPU: `setsid nohup run_workerN.sh <host> < /dev/null &` |
| `hdD/grab_gpus.sh` | starts a worker on compute-6-4/6-5 when its GPU is idle and no LLM server runs there |

Outputs: `data/hdD/D<Δ>/L<L>/{u,v<λ>}/hd_summary.csv` (c = 2), `data/hdD/c4/D0.3/L512/` (c = 4), with
`out_seed*.txt`, `warnings.txt` and the critical-field dumps. A copy of the c = 1 pilot data of vader
(`data/voronoi_pilot`, 3 GB) is in `~/Codigos/voronoi/data/vader_copy/`. The quasi-static pilot (`data/qs`) has not been analysed.
