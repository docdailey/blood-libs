# ppocr

Finds and reads lines of text with PaddleOCR's small networks, without Python, PaddlePaddle or OpenCV. macOS only.

```blood
provide { onnx.Accelerate, std.tasks.PoolTasks } {
    let finder = ppocr.Finder.open(std.sys.Fs.read("ch_PP-OCRv4_det_infer.onnx")?)?
    let scribe = ppocr.Scribe.open(std.sys.Fs.read("ch_PP-OCRv4_rec_infer.onnx")?, "")?
    for l in ppocr.read(finder, scribe, ppocr.Picture { pixels, wide, high })? { dbg((l.text, l.sure)) }
}
```

- **`Finder.find`** gives the places with text, also slanted ones, from top to bottom. **`Picture.cut`** lays one level, for this package's reader or another.
- **`Scribe.read`** reads one line. Its letters come with the file, or as a list.
- The networks aren't part of this package. They are PaddleOCR's, under the Apache License 2.0, in the ONNX form that RapidOCR publishes. The steps around them follow PaddleOCR's.

Numbers found, and how many of those given were right, on public forms, statements and bills at 150 dots an inch:

| | 63 pages | 63 other pages |
|---|---|---|
| this package | 83.5%, 96.1% right | 87.8%, 94.7% right |
| RapidOCR with the same networks | 83.0%, 95.8% right | 87.7%, 95.0% right |

The reading network often leaves out the spaces between English words. It hardly ever makes anything up, which makes it a good second opinion. A page takes about 1.2 seconds on an M3 Ultra, half of it to find the lines.
