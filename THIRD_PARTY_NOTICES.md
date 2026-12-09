# Third-party notices

The research harness ports code from the projects below. Each is used under the MIT license, and
its notice is reproduced here as that license requires.

## flokr

`crates/harness-tui` ports flokr's terminal visual language: the braille line graph and
sparkline (`src/graph.rs`, ported nearly verbatim from flokr's `src/graph.rs`), the lifecycle
glyphs and spinner clock (`src/glyphs.rs`, from flokr's `src/icons.rs`), the status roll-up
(from `src/status.rs`), and the palette, breathing cue, border beam and age formatting
(`src/theme.rs`, `src/render.rs`, from `src/sidebar.rs` and `src/config.rs`).
Source: <https://github.com/stackedlol/flokr>.

```
MIT License

Copyright (c) 2026 stackedlol

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## herdr-icon-agent-ui (via flokr)

flokr's lifecycle-state glyphs and agents-tree layout, which `crates/harness-tui/src/glyphs.rs`
and the sidebar rows in `src/render.rs` carry forward, are themselves ported from
[herdr-icon-agent-ui](https://github.com/qintmb/herdr-icon-agent-ui). No font or logo
codepoints from it are bundled here.

```
MIT License

Copyright (c) 2025 qintmb

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
