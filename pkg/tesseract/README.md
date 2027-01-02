# tesseract

Reads a line of text with the networks that Tesseract 4 and 5 use, without Tesseract. Pure Blood, on any system.

```blood
let scribe = tesseract.Scribe.open(std.sys.Fs.read("eng.traineddata")?)?
// A byte of grey for each pixel of one line.
let (text, sure) = scribe.read(grey, wide, high)?
```

- It opens `.traineddata` files with a network in whole numbers, which are the small and usual ones. It has been tried with English.
- It reads lines; finding them is another's work. [`ppocr`](../ppocr) does that well.
- It has no dictionary, so that what it gives is what it saw. Tesseract's own mends an `IIl` to `III` now and then.
- The networks aren't part of this package. The way through them follows [Tesseract](https://github.com/tesseract-ocr/tesseract)'s source, which is under the Apache License 2.0.

Of the letters in 240 lines from public forms and bills, 98% are the same as Tesseract 5.5's. Numbers found on whole pages, and how many of those given were right, at 150 dots an inch:

| | 63 pages | 63 other pages |
|---|---|---|
| this package, with lines from `ppocr` | 93.0%, 96.8% right | 95.6%, 95.0% right |
| Tesseract with its own | 88.8%, 94.6% right | 93.0%, 93.7% right |

A line takes 13 ms on one core of an M3 Ultra.
