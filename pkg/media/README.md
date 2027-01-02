# media

Turns the contents of picture, PDF and video files into pixels, with the decoders macOS comes with. macOS only; the Command Line Tools build the small Objective-C part.

```blood
provide { media.Driver, std.sys.Host } {
    let f = media.File.open(std.sys.Fs.read("letter.pdf")?)?
    defer media.File.close(move f)
    let (w, h) = f.size(0)? // in points, for a PDF
    let pixels = f.draw(0, (w * 2.0).to_u64(), (h * 2.0).to_u64())?
}
```

- **Pictures:** JPEG, PNG, WebP, HEIC, GIF, TIFF and whatever else the system reads, turned the way up they were taken, on white. Of one that moves, the first frame.
- **PDFs:** `pages` of them, each drawn at any size.
- **Videos:** `File.times` says when each frame is shown, and `File.frame` gives one, upright and at any size. Quick in order, slow going back. The contents go into a temporary file, which is gone after `close`.
- Anything over 250 million pixels, locked or unknown is refused.
- Each file can be used by one task at a time, and different files by different tasks at once.

Decoding foreign files is where many security holes have been found. This runs the system's decoders in your own process, so give it only files you would open.
