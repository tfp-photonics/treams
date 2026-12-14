---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
  formats: md:myst
kernelspec:
  name: python3
  language: python
  display_name: Python 3 (ipykernel)
---

# Nonlocal Infinite Cylinder TMatrixC

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np
```

```{code-cell}
import treams
```

```{code-cell}
hw = np.linspace(0.6, 0.8, 200)
kp = 5.9 / 197.327
gamma = 0.1 / 5.9
eps_metal = 1 - 1 / (hw**2 + 1j * gamma * hw)
radius = 5
mmax = 3
dparams = (0.2 + 0.02j, 0)
```

```{code-cell}
xw_local = np.zeros_like(hw)
xw_nonlocal = np.zeros_like(hw)
for i, (k0, eps) in enumerate(zip(kp * hw, eps_metal)):
    local = treams.TMatrixC.cylinder([0], mmax, k0, radius, [eps, 1])
    nonlocal_ = treams.TMatrixC.cylinder(
        [0], mmax, k0, radius, [eps, 1], dparams=dparams
    )
    xw_local[i] = local.xw_ext_avg / (2 * radius)
    xw_nonlocal[i] = nonlocal_.xw_ext_avg / (2 * radius)
```

```{code-cell}
fig, ax = plt.subplots()
ax.plot(hw, xw_local)
ax.plot(hw, xw_nonlocal)
ax.set_xlabel("$\\omega / \\omega_p$")
ax.set_ylabel("Extinction efficiency")
ax.legend(["Local", "Nonlocal"])
fig.show()
```
