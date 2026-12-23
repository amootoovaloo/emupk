<p align="center"><img src="docs/_static/emupk-lockup.png" alt="emupk" width="420"></p>

<p align="center"><b>An emulator of the 3D matter power spectrum and weak lensing</b></p>

[![Documentation](https://img.shields.io/badge/docs-amootoovaloo.github.io%2Femupk-1f5eb8)](https://amootoovaloo.github.io/emupk/)
[![arXiv](https://img.shields.io/badge/arXiv-2005.06551-red)](https://arxiv.org/abs/2005.06551)
[![arXiv](https://img.shields.io/badge/arXiv-2105.02256-red)](https://arxiv.org/abs/2105.02256)
[![License](https://img.shields.io/github/license/amootoovaloo/emupk)](LICENSE)

`emupk` predicts the non-linear matter power spectrum of CLASS in about a millisecond, with its error and its derivatives. It
uses Gaussian Processes for each part of

$$P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0).$$

The median difference from CLASS is 0.003%, and the largest is 0.47%, over 200 test cosmologies.

![The power spectrum follows as each cosmological parameter changes, and CLASS then agrees with the emulator](examples/figures/emupk.gif)

*Solid line: `emupk`. Dashed line: CLASS.*

## Install

```bash
pip install git+https://github.com/amootoovaloo/emupk.git
```

The trained emulator comes with it.

## Use

```python
from emupk import Emulator

emulator = Emulator.load()
cosmo = {"omega_cdm": 0.12, "omega_b": 0.0224, "ln10^{10}A_s": 3.044, "n_s": 0.965, "h": 0.67}

power = emulator.predict_power(cosmo, error=True, first_der=True)
power.mean, power.error, power.first_der
```

## Learn more

The **[documentation](https://amootoovaloo.github.io/emupk/)** has everything else:

- [Get started](https://amootoovaloo.github.io/emupk/get-started.html): units, prior box and all quantities
- [Tutorials](https://amootoovaloo.github.io/emupk/tutorials/index.html): from the power spectrum to weak lensing, a Fisher
  forecast, a posterior, and training your own emulator
- [How it works](https://amootoovaloo.github.io/emupk/how-it-works.html) and its
  [accuracy](https://amootoovaloo.github.io/emupk/accuracy.html)
- [Changes since the papers](https://amootoovaloo.github.io/emupk/challenges-and-changes.html#changes-since-the-papers): this version compresses each part with
  a principal component analysis (PCA)

## Citation

If you use this code in your research, please cite [2005.06551](https://arxiv.org/abs/2005.06551) and
[2105.02256](https://arxiv.org/abs/2105.02256):

```bibtex
@ARTICLE{2020MNRAS.497.2213M,
       author = {{Mootoovaloo}, Arrykrishna and {Heavens}, Alan F. and {Jaffe}, Andrew H. and {Leclercq}, Florent},
        title = {Parameter inference for weak lensing using Gaussian Processes and MOPED},
      journal = {\mnras},
         year = 2020,
        month = jul,
       volume = {497},
       number = {2},
        pages = {2213-2226},
          doi = {10.1093/mnras/staa2102},
archivePrefix = {arXiv},
       eprint = {2005.06551},
 primaryClass = {astro-ph.CO}
}

@ARTICLE{2022A&C....3800508M,
       author = {{Mootoovaloo}, A. and {Jaffe}, A.~H. and {Heavens}, A.~F. and {Leclercq}, F.},
        title = {Kernel-based emulator for the 3D matter power spectrum from CLASS},
      journal = {Astronomy and Computing},
         year = 2022,
        month = jan,
       volume = {38},
          eid = {100508},
        pages = {100508},
          doi = {10.1016/j.ascom.2021.100508},
archivePrefix = {arXiv},
       eprint = {2105.02256},
 primaryClass = {astro-ph.CO}
}
```
