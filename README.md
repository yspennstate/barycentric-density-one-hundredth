# A Hölder exponent of one hundredth for the barycentric density

**Joshua Paik and Yitzchak Shmalo** · December 2026

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Theorem 1](main.pdf#page=2)

## Abstract

In a flat triangle normalized to have extreme vertices at zero and one, where does the third vertex tend to lie under random barycentric subdivision? We prove that the stationary law has an everywhere positive density with Hölder exponent 1/100, including at the ends of the folded interval. The corresponding marked density varies real analytically in the six probabilities near the uniform law. The proof counts near tangencies of integral projective maps and estimates two exponential moments. We average a reverse decoding probability over all words for each map. The two moments reduce to four inequalities for positive interpolants, verified by integer arithmetic.

## Related work

This self-contained revision extends [the earlier equal-weight result](https://doi.org/10.5281/zenodo.25304772). That version remains available as issued. The [stationary density paper](https://doi.org/10.5281/zenodo.25179479) contains the original pair count, reproduced here in Section 15. An earlier [parameter study](https://doi.org/10.5281/zenodo.25177666) proved analytic dependence in a fractional Sobolev space. Here the density varies analytically in the Hölder norm of exponent 1/100.

## Reading the proof

- Sections 1–6 reduce regularity to two bounds on groups of maps.
- Sections 7–10 average over all words that give the same map. A companion direction and a residue modulo a power of two keep track of the two costs in the bounds.
- Sections 11–14 turn the remaining estimates into four inequalities that can be checked with integers.
- Section 15 explains the lattice count and the independent checks of the reverse decisions.

The final table links each symbol to its section and to the passage that introduces it. The [notation map](main.notation.json) records the targets for this PDF and source.

## Reproducing the finite estimates

Keep the four Python files together. With Python 3.10 or later and NumPy installed, run the following commands in this directory. The programs require no downloaded data and make no network requests.

```sh
python certify_moments.py
python test_moment_decoder.py
python test_moment_samples.py
```

The first command builds candidate tables with [moment_tables.py](moment_tables.py) and checks them with directed integer bounds. Floating point helps choose the candidates. Each accepted set of candidates must satisfy the same strict inequalities. On Python 3.14.10 with NumPy 2.5.4 the four upper ratios at the vertices had the following numerators with common denominator 67,108,864.

| Row in Section 9 | Program case | Diagonal | Full surface |
| --- | --- | ---: | ---: |
| 1 | 0 | 63,226,037 | 63,806,073 |
| 2 | 1 | 66,366,898 | 68,761,611 |

The decoder check compares 141,840 decisions through length five. The last command independently evaluates four samples with 64 decimal digits of precision. These diagnostics supplement the integer certificate. The proof also requires the arguments in the text that justify the reduction to the finite estimates.

To rebuild the document, run `pdflatex main.tex` until the labels and table widths stabilize. A new PDF may have a different checksum.
