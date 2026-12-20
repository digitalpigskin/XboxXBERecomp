# Upstream

This is a fork of XboxXBERecomp, developed for
[college-football-2004](https://github.com/digitalpigskin/college-football-2004).

| | |
|---|---|
| Upstream | https://github.com/abilliontokens/XboxXBERecomp (itself a fork of TGP482/XboxXBERecomp) |
| Base branch | upstream `sims1-port`, at its commit `2c5c844` (`89a6d55` in this repository) |
| Our branch | `college-football-2004` |
| License | MIT (unchanged, see `LICENSE`) |

Our changes add a Vulkan/Linux backend path, D3D8/DirectSound/XInput HLE fixes, kernel
memory fixes and a metadata-only XDK 5455 signature set. Generic fixes should be offered
upstream as pull requests; game-specific diagnostics should migrate into the game repo's hooks.

To sync with upstream:

```sh
git remote add upstream https://github.com/abilliontokens/XboxXBERecomp
git fetch upstream
git rebase upstream/sims1-port   # or merge
```
