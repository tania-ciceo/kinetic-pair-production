# kinetic-pair-production
kinetic-pair-production is a relativistic Vlasov–Ampère solver with Schwinger pair creation and Pauli blocking. It is used to get a better understanding of the electrosphere of bare strange stars.

The solver evolves the electron and positron distributions in a three-dimensional phase space, the height above the quark surface and the momenta along and across the field, together with the electric field. It uses a semi-Lagrangian scheme free of numerical diffusion, and the array operations run on an NVIDIA GPU through CuPy.

## Requirements

- an NVIDIA GPU with a recent CUDA driver
- Python 3.12
- the packages in `requirements.txt`, pinned to the versions used for the article

```
pip install -r requirements.txt
```

The results of the article were obtained with Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1 and CuPy 14.2.0 (CUDA 12.9 runtime), on an NVIDIA A100 SXM GPU with 80 GB of memory.

## Reproducing the article

`run_queue.sh` runs the GPU calculations of the article. The groups are listed at the top of the file, together with the figures and the table each one gives. From the repository folder

```
bash run_queue.sh list          # print the jobs
bash run_queue.sh A B C D E     # the runs used in the article
```

Each job writes `results/<name>.npz` and `logs/<name>.log`. A production run of group A takes about 67 minutes on the A100.

The validation tests of the solver run with

```
python tests/test_validation.py
```

## Data of the article

The `data` folder holds the outputs behind the figures and Table 1 of the article. New runs write to `results/` instead, so these files are never overwritten or mistaken for finished jobs.

| file | content |
|---|---|
| `run_T3_z120.npz`, `run_T6_z120.npz`, `run_T7_z120.npz`, `run_T9_z120.npz` | production runs (group A) at T = 3, 6, 7 and 9 m_e |
| `run_T3_z120_coll.npz`, `run_T6_z120_coll.npz`, `run_T7_z120_coll.npz`, `run_T9_z120_coll.npz` | the same runs with collisions (group B), for the collisional suppression in Table 1 |
| `static_sweep.npz` | static rate versus the number of longitudinal momentum points, with the power-law fits, at the four temperatures |
| `evolved_sweep.npz` | rate at t = 17 versus the number of longitudinal momentum points, with the power-law fits (groups C and D) |
| `static_rate_vs_T.npz` | static rate and surface field as functions of T, and the rate without Pauli blocking |

The inflation factor of Table 1, the field energy over z < 30 at t = 17 divided by that of the static field, follows from the production runs with

```
python scripts/inflation_factor.py data/run_T3_z120.npz data/run_T6_z120.npz data/run_T7_z120.npz data/run_T9_z120.npz
```

## Citation

If you use this code, please cite the article

T.-F. Ciceo and T. Harko, *Kinetic Schwinger Pair Production in the Electrosphere of Strange Stars* (in preparation)

and the archived version of the code, DOI: to be added.

## License

MIT, see `LICENSE`.
