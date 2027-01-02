# vision

Reads the text in pictures with the recognizer built into macOS, and finds the page in a photo. It is Blood all the way down to the system's own classes: no Objective-C, and nothing to install. macOS only.

```blood
provide { vision.Apple, vision.AppleReader } {
    // Red, green, blue and an unused byte for each pixel, as `media` draws them.
    for l in vision.Reader.read(pixels, wide, high, vision.Options {})? { dbg((l.text, l.sure, l.left, l.top)) }
}
```

- **`Reader.read`** gives lines, or the parts of lines in columns, roughly from top to bottom, each with its place and how sure the system is. `Options` has a quicker and worse reader, languages, whether letters may be put right by what makes words (turn it off for part numbers), words to know, and other readings of each line.
- **`Reader.page`** gives the corners of a page in a photo.
- **`Reader.languages`** lists what it can read.
- Several tasks can read at once.
- `Reader` is a service, so a test can provide a layer of its own instead of `AppleReader`.

The first read in a new build of a program takes 20 to 35 seconds, in which the system gets its model ready; after that a full page takes 0.15 to 0.3. A server should read something small when it starts.

On 63 pages of public forms, statements and bills at 150 dots an inch, it found 93.9% of the numbers, and 97.6% of those it gave were right. It reads what is there and hardly ever passes over a line, but knows nothing of tables or the order of columns. [`llm-serve`](../../apps/llm-serve) uses it to check what a language model makes of a page.
