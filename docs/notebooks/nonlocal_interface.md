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

# Nonlocal Interface via SMatrices

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np
```

```{code-cell}
import treams
```

```{code-cell}
hw = np.linspace(0.64, 0.72, 200)
k = np.linspace(0.1, 15, 200)
kp = 5.9 / 197.327
gamma = 0.1 / 5.9
eps_metal = 1 - 1 / (hw**2 + 1j * gamma * hw)
dparams = (-(0.2 + 0.02j), 0)
```

```{code-cell}
pwb = treams.PlaneWaveBasisByComp.default(np.stack([kp * k, np.zeros_like(k)], -1))
r_local = np.zeros((len(hw), len(k)))
r_nonlocal = np.zeros((len(hw), len(k)))
for i, (k0, eps) in enumerate(zip(kp * hw, eps_metal)):
    local = treams.SMatrices.interface(pwb, k0, [1, eps], poltype="parity")
    nonlocal_ = treams.SMatrices.interface(
        pwb, k0, [1, eps], poltype="parity", dparams=dparams
    )
    r_local[i] = np.diag(np.asarray(local[1, 0]))[pwb.pol == 1].imag
    r_nonlocal[i] = np.diag(np.asarray(nonlocal_[1, 0]))[pwb.pol == 1].imag
```

```{code-cell}
fig, ax = plt.subplots()
pcm = ax.pcolormesh(
    k, hw, r_local, shading="nearest", cmap="inferno_r", vmin=0, vmax=45
)
cb = plt.colorbar(pcm)
cb.set_label("Im $r_\\mathrm{TM}$")
ax.set_xlabel("$c k_\\parallel / \\omega_p$")
ax.set_ylabel("$\\omega / \\omega_p$")
ax.set_title("Local")
fig.show()
```

```{code-cell}
fig, ax = plt.subplots()
pcm = ax.pcolormesh(
    k, hw, r_nonlocal, shading="nearest", cmap="inferno_r", vmin=0, vmax=45
)
cb = plt.colorbar(pcm)
cb.set_label("Im $r_\\mathrm{TM}$")
ax.set_xlabel("$c k_\\parallel / \\omega_p$")
ax.set_ylabel("$\\omega / \\omega_p$")
ax.set_title("Nonlocal")
fig.show()
```
