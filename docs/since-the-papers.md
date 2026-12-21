# Changes since the papers

`emupk` was introduced in [2105.02256](https://arxiv.org/abs/2105.02256), after a first application in
[2005.06551](https://arxiv.org/abs/2005.06551). This version is slightly modified. The formalism is the same:

- the decomposition $P(k, z) = A(z)\,[1 + q(k, z)]\,P_\mathrm{lin}(k, 0)$
- semi-parametric Gaussian Processes, with a second-order polynomial and an RBF kernel
- analytic first and second derivatives
- 1,000 training points from the same Latin hypercube

## Principal components

The main change is **what each Gaussian Process learns**. In the original version, there was one for every point of the grid:
20 redshifts for $A$, 40 wavenumbers for $P_\mathrm{lin}$, and all 800 pairs of them for $q$. Now each part is compressed with a
principal component analysis (PCA), and there is one Gaussian Process for the weight of each
{ref}`principal component <principal-components>`.

| | Original | This version |
|---|---|---|
| Gaussian Processes | 860, one for each grid point | 55, one for each principal component |
| Grid | 40 wavenumbers, 20 redshifts | 401 wavenumbers, 26 redshifts |

Neighbouring points of the grid carry almost the same information, so little is lost: the principal components that are left
out change $\ln P$ by about $10^{-4}$. In return, the grid can be much finer, which is needed to resolve the baryon acoustic
oscillations.

## Other changes

| | Original | This version |
|---|---|---|
| Learned quantities | $A$, $q$ (or $1 + q$) and $\log_{10} P_\mathrm{lin}$ | $\ln A$, $\ln(1 + q)$ and $\ln P_\mathrm{lin}$ |
| $A_s$ and $n_s$ in $P_\mathrm{lin}$ | Learned | Known exactly |
| Redshifts | $z \le 4.66$ | $z \le 5$ |
| Prior box | Wider | {ref}`Narrower <prior-box>` |
| Units of $P$ | Mpc³ | (Mpc/$h$)³ |

- **The training set was made again.** In the original one, CLASS had not found the non-linear scale for some cosmologies, which
  caused {ref}`jumps <jumps>`. The narrower prior box avoids them.
- **Baryon feedback** now takes $k$ in $h$/Mpc, as in the published fit. Before, $k$ was divided by $h$ once more.
- **Second derivatives** of $P(k, z)$ are now symmetric. Before, some mixed terms were not combined correctly.
- **The lensing spectra** no longer need CLASS.

## Links in the papers

The papers link to `github.com/Harry45/emuPK` and `emupk.readthedocs.io`. These are the earlier addresses of this repository and
of this documentation. They are now [github.com/amootoovaloo/emupk](https://github.com/amootoovaloo/emupk) and
[amootoovaloo.github.io/emupk](https://amootoovaloo.github.io/emupk/).
