# CorrelationSampler-python (`loki`; trickster brother of Thor)

`loki` will compute correlation statistics of scalar and vector fields, such as structure functions and autocorrelation functions, by sampling sets of points (pairs first) from a [jormi](https://github.com/AstroKriel/PythonHelpers) field. It is the Python pilot for `thor`, the Julia version. Nothing is implemented yet.

## Getting set up

`loki` is developed as a submodule of [sindri](https://github.com/AstroKriel/PythonRoutines), and expects `jormi` to sit next to it in `submodules/`:

```bash
cd Asgard/sindri/submodules/loki
uv sync
```

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
