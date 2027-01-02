# blood-libs

Libraries written in [Blood](https://blood-lang.org/). `milp`, `routing`, `llm` and `tesseract` are pure Blood; the GPU libraries include a little C to reach the system's GPU driver.

| Library | What it does |
|---|---|
| [`milp`](pkg/milp) | Solves linear and mixed-integer linear programs, on one thread or all cores |
| [`routing`](pkg/routing) | Plans delivery routes for mixed fleets, with depots, time windows and capacities |
| [`metal`](pkg/metal) | Runs compute shaders on Apple GPUs, with common operations ready made |
| [`cuda`](pkg/cuda) | The same for NVIDIA GPUs |
| [`media`](pkg/media) | Turns picture, PDF and video files into pixels with the system's own decoders, on macOS |
| [`vision`](pkg/vision) | Reads the text in pictures with the recognizer built into macOS |
| [`ppocr`](pkg/ppocr), [`tesseract`](pkg/tesseract) | Read text with the networks of PaddleOCR and of Tesseract, without either program |
| [`onnx`](pkg/onnx) | Runs small networks from ONNX files on the processor, on macOS |
| [`milp-metal`](pkg/milp-metal), [`milp-cuda`](pkg/milp-cuda) | Run the relaxation of large `milp` models on a GPU |
| [`llm`](pkg/llm) | Reads language-model files, turns text into tokens and back, writes out conversations with tools, and holds replies to a JSON Schema |
| [`llm-metal`](pkg/llm-metal) | Runs a language model on an Apple GPU straight from its files: Qwen3, Qwen 3.5 to 3.8 and Qwen 4, several conversations at once, with pictures and videos |

[Benchmarks](BENCHMARKS.md) compare five GPUs, cuOpt and HiGHS.

Programs that use them live in `apps/`. [`milp-solve`](apps/milp-solve) solves a problem in MPS format and prints one line of JSON. [`lp-solve`](apps/lp-solve) solves large linear programs on an NVIDIA GPU and reports the errors. [`vrp-solve`](apps/vrp-solve) plans routes for a VRPLIB file and can compare strategies. [`llm-run`](apps/llm-run) answers a prompt with a model in MLX's file format and checks the engine against reference answers. [`llm-serve`](apps/llm-serve) serves such a model to other programs on the same machine, in the form of OpenAI's chat completions, with tool calls and JSON replies.

## Use a library

For `milp`:

```sh
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/milp --name milp --caps Scheduler
```

`routing` uses `milp`, so first let `milp` use threads. Add this line to your `package.blood`:

```blood
grants: [Grant { via: ["routing", "milp"], caps: [.Scheduler] }]
```

Then:

```sh
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/routing --name routing --caps Scheduler
```

## Work on this repository

It pins Blood 0.0.28.

```sh
blood check
blood test --release
blood build milp_solve.main --release -o milp-solve
```

These libraries are new, so expect the APIs to change.

## License

[MIT](LICENSE). This also covers `v0.1.0`, which was tagged before the license file was added.
