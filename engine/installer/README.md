# aquarius local installer

user-local installation of Engine 1.4.0 into `~/.local` on macOS (`arm64` Apple Metal) and Linux (`NVIDIA CUDA` + C++17 reference), requiring no `sudo`.

## preview before installing

```bash
curl -fsSLO https://aquariuslab.org/install.sh
less install.sh
sh install.sh
```

## offline installation from checksummed tarball

```bash
sh engine/installer/install.sh \
  --from-tarball aquarius-1.4.0.tar.gz \
  --prefix ~/.local
```

## verify installation

```bash
aq --version
aq doctor
aq run --a17-anchor
```
