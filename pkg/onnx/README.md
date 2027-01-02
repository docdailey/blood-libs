# onnx

Runs small neural networks from ONNX files on the processor, with Apple's Accelerate library for the large multiplications. Nothing to install. macOS only.

```blood
provide { onnx.Accelerate } {
    let net = onnx.Net.open(std.sys.Fs.read("model.onnx")?)?
    let out = net.run(onnx.Tensor.of([1, 3, high, wide], numbers))?
}
```

- It is made for networks with one input that work on pictures, such as those of PaddleOCR, and knows 29 kinds of step, among them convolutions, pooling, sums, matrix products and softmax. `Net.open` refuses a file that needs any other.
- `net.notes` has what the file says about itself, such as the letters a reader knows.
- One network can be run by several tasks at once. Each run uses one thread for everything but the large multiplications, which Accelerate may spread out.

On PP-OCRv4's two networks every output is within 0.0002 of ONNX Runtime 1.28's. Finding text in a picture of 1280 by 1664 pixels takes 543 ms on an M3 Ultra, against 514 for ONNX Runtime on one thread.
