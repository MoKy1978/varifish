<div align="center">

<h1>varifish</h1>

A free and strong UCI engine for chess and its variants, written in Rust.

[Download](https://github.com/aiorla/varifish/releases/latest)
·
[Try it in your browser](https://solvedchess.com/varifish)
·
[Report a bug](https://github.com/aiorla/varifish/issues)

[![Release](https://img.shields.io/github/v/release/aiorla/varifish?label=release)](https://github.com/aiorla/varifish/releases/latest)
[![License](https://img.shields.io/github/license/aiorla/varifish)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/aiorla/varifish/test.yml?label=tests)](https://github.com/aiorla/varifish/actions/workflows/test.yml)

</div>

## Overview

varifish is a translation of [Stockfish](https://github.com/official-stockfish/Stockfish)
into Rust. Chess and Chess960 follow Stockfish's search. Each of the other
variants has its own neural network.

Play [Atomic](https://lichess.org/variant/atomic),
[Three-check](https://lichess.org/variant/threeCheck),
[Crazyhouse](https://lichess.org/variant/crazyhouse) or
[Antichess](https://lichess.org/variant/antichess) in a chess GUI or at
[solvedchess.com/varifish](https://solvedchess.com/varifish).

## Strength

These matches used varifish **0.2.0** in Atomic and **0.3.0** in the other
three variants. Each engine used one thread on a Ryzen 7 7700. Openings
came from balanced positions reached by strong Lichess players.

| Variant | varifish against | Time control | Game pairs | Elo |
| --- | --- | --- | --- | --- |
| Atomic | Atomic-Stockfish | 40 s + 0.4 s | 1,000 | +38.7 [+33.6, +43.9] |
| Three-check | Fairy-Stockfish | 8 s + 0.08 s | 1,000 | +183.7 [+168.6, +199.5] |
| Crazyhouse | Fairy-Stockfish | 8 s + 0.08 s | 1,000 | +96.6 [+82.4, +111.0] |
| Antichess | Fairy-Stockfish | 8 s + 0.08 s | 1,000 | +53.6 [+42.6, +64.6] |

The opponents were [Atomic-Stockfish at 63238876](https://github.com/Belzedar94/Atomic-Stockfish/commit/63238876)
and [Fairy-Stockfish at 52838835](https://github.com/fairy-stockfish/Fairy-Stockfish/commit/52838835).
The Atomic and Antichess networks below have changed since these matches.

The current chess reference is Stockfish
[`feb944e2`](https://github.com/official-stockfish/Stockfish/commit/feb944e2d7a5549e46a7fa741422e2729b4be706).
We compare evaluations, principal variations and best moves at fixed
search limits.

## Getting started

### Download

Download the archive for your computer from the
[latest release](https://github.com/aiorla/varifish/releases/latest):

| Computer | Archive |
| --- | --- |
| Windows on Intel or AMD | `windows-x86-64` |
| Linux on Intel or AMD | `linux-x86-64` |
| Linux on 64-bit ARM | `linux-arm64` |
| Mac with Apple silicon | `macos-apple-silicon` |

The program finds what your processor can do and runs the fastest build it
has for it, from `x86-64` to `x86-64-avx512icl` on Intel and AMD, and
`armv8` or `armv8-dotprod` on ARM, as Stockfish's do.

On Linux, varifish needs Ubuntu 22.04, Debian 12 or newer (glibc 2.34).

Each variant, chess included, plays with a network of its own, which is not
in the archive: download the ones you need from the
[networks release](https://github.com/aiorla/varifish/releases/tag/networks)
and save them next to the program.

### Playing chess

1. Download
   [`chess-6abd563d6cfa.nnue`](https://github.com/aiorla/varifish/releases/download/networks/chess-6abd563d6cfa.nnue)
   and save it next to the program. It is Stockfish's network
   `nn-6abd563d6cfa.nnue`, unchanged.
2. Add varifish to any GUI that takes UCI engines, such as
   [En Croissant](https://encroissant.org),
   [Cute Chess](https://github.com/cutechess/cutechess),
   [Nibbler](https://github.com/rooklift/nibbler) or
   [Arena](http://www.playwitharena.de).

For Chess960 (Fischer Random), use the same network and set `UCI_Chess960` to
`true`; castling moves are written from the king's square to its rook's square.

### Playing Atomic

1. Download
   [`atomic-0a724ee71c74.nnue`](https://github.com/aiorla/varifish/releases/download/networks/atomic-0a724ee71c74.nnue)
   and save it next to the program.
2. In a GUI that plays variants, such as
   [Cute Chess](https://github.com/cutechess/cutechess), choose Atomic;
   elsewhere, set the option `UCI_Variant` to `atomic`.

### Playing Three-check

1. Download
   [`3check-ae396b7e8123.nnue`](https://github.com/aiorla/varifish/releases/download/networks/3check-ae396b7e8123.nnue)
   and save it next to the program.
2. Choose Three-check in a GUI that plays variants, or set the option
   `UCI_Variant` to `3check`.

Without its network, varifish plays Three-check far weaker, with chess's
network if that one is there, and says so when it starts to search. Its FENs count the checks each side has still to
give after the en passant square, as Lichess's do (`3+3` at the start), or the
checks given at the end, as XBoard's do (`+0+0`).

### Playing Crazyhouse

1. Download
   [`crazyhouse-b39a7a9b9831.nnue`](https://github.com/aiorla/varifish/releases/download/networks/crazyhouse-b39a7a9b9831.nnue)
   and save it next to the program.
2. Choose Crazyhouse in a GUI that plays variants, or set the option
   `UCI_Variant` to `crazyhouse`.

As in Three-check, varifish plays far weaker without its network. Its FENs accept pockets in brackets (`[QNp]`) or after an
extra slash (`/QNp`), mark promoted pieces with `~`, and write drops in UCI as
`P@e4`.

### Playing Antichess

1. Download
   [`antichess-f0223e0d8dbd.nnue`](https://github.com/aiorla/varifish/releases/download/networks/antichess-f0223e0d8dbd.nnue)
   and save it next to the program.
2. Choose Antichess in a GUI that plays variants, or set the option
   `UCI_Variant` to `antichess`.

As in the other variants, varifish plays far weaker without its network. It
follows Lichess rules: captures are mandatory, there is no
check or castling, pawns may also promote to a king (`e7e8k`), and losing all
pieces or being stalemated wins.

### Options

varifish takes Stockfish's UCI commands and options. The main ones:

| Option | Default | What it does |
| --- | --- | --- |
| `Threads` | 1 | The cores to search with. |
| `Hash` | 16 | The memory for the search, in MB. |
| `MultiPV` | 1 | The number of best lines to show. |
| `UCI_Variant` | `chess` | `chess`, `atomic`, `3check`, `crazyhouse` or `antichess`. |
| `UCI_Chess960` | `false` | Plays Chess960 (X-FEN / Shredder-FEN castling rights and king-to-rook castling moves). |
| `UCI_ShowWDL` | `false` | Reports win, draw and loss chances in search output (chess and Atomic). |
| `EvalFile` | empty | Another network, or a variant's in another folder. Empty, each variant's own, next to the program. |
| `SyzygyPath` | empty | Syzygy tablebases: `.rtbw`/`.rtbz` for chess (up to 7 pieces), `.atbw`/`.atbz` for Atomic and `.gtbw`/`.stbw`/`.gtbz`/`.stbz` for Antichess (up to 6 pieces, which [Lichess offers](https://tablebase.lichess.ovh/tables/)); none for Three-check or Crazyhouse. |

A command given on the command line runs on its own, as in `./varifish bench`,
which needs chess's network next to the program.

## Building from source

With `make`, `curl` and [Rust](https://rustup.rs):

```sh
make build chess-net
printf 'setoption name EvalFile value nets/chess-6abd563d6cfa.nnue\nbench\nquit\n' | ./varifish
```

`make build` builds for this computer, and `make chess-net` downloads chess's
network into `nets/` (`make net` downloads every variant's, and `make
atomic-net`, `3check-net`, `crazyhouse-net` and `antichess-net` one each);
`make help` lists the other builds, among them `ARCH=x86-64-universal` and
`ARCH=arm64-universal`, which the releases build, `make bolt` (Linux BOLT
layout with LLVM's `bolt`), `make pgo` (single-ARCH LLVM PGO with
`rustup component add llvm-tools`, as macOS releases use), and `ARCH=wasm32` /
`ARCH=wasm32-relaxed-simd` for web pages. `cargo test` runs the tests.

### The browser build

For the browser, `web/build.sh` packages both the plain SIMD and relaxed SIMD
WebAssembly builds with `web/varifish.js` and its workers into `web/dist` (or
the folder given last), gzipped with a `manifest.json` indexing each variant's
files under `games`:

```sh
rustup target add wasm32-wasip1-threads
make net
web/build.sh \
    --network chess=nets/chess-6abd563d6cfa.nnue \
    --network atomic=nets/atomic-0a724ee71c74.nnue \
    --network 3check=nets/3check-ae396b7e8123.nnue \
    --network crazyhouse=nets/crazyhouse-b39a7a9b9831.nnue \
    --network antichess=nets/antichess-f0223e0d8dbd.nnue \
    [--tablebases DIR] [--share DIR]... [OUT]
```

Chess960 reuses `chess`'s network with `UCI_Chess960` enabled. `--tablebases`
includes Atomic's 3- and 4-piece `.atbw` files; `--share DIR` references
identical files from a sibling build folder instead of copying them. See
[web/varifish.js](web/varifish.js) for the JavaScript API. Because threads share
memory, serve the page cross-origin isolated
(`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`).

## Acknowledgements

- [Stockfish](https://github.com/official-stockfish/Stockfish), which
  varifish translates, and its developers.
- [Atomic-Stockfish](https://github.com/Belzedar94/Atomic-Stockfish) by
  Belzedar, whose Atomic rules, search and tablebase support varifish's
  Atomic began from, and whose network its own Atomic network grew from.
- [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish),
  from which parts of Atomic's and Antichess's search come, and whose games
  and scores, with networks by nishibuya for Three-check, by Belzedar for
  Crazyhouse and by Fabian Fichter for Antichess, trained varifish's networks
  for those variants.
- [Leela Chess Zero](https://storage.lczero.org/files/training_data), whose
  data, under the
  [Open Database License](https://opendatacommons.org/licenses/odbl/odbl-10.txt),
  trained Stockfish's chess network, which varifish plays chess with.

## License

varifish is free software under the
[GNU General Public License, version 3](LICENSE) or later. You may use it,
share it, sell it or build on it; whenever you distribute it, include the
license and the source code, or where to find it, and share your changes
under the same license. As a translation of Stockfish and Atomic-Stockfish,
its authors include theirs ([AUTHORS](AUTHORS)).

Chess's network is Stockfish's, under Stockfish's license, the same. The
other variants' networks are varifish's own, under the same license. Atomic's
was trained on games that varifish played against itself, their positions
scored by its searches with a network fine-tuned from Atomic-Stockfish's;
Three-check's and Crazyhouse's on games that Fairy-Stockfish played and scored
with the networks above, and Antichess's on those games together with varifish's
own games scored with its earlier Antichess network derived from them, used with
the original network authors' permission.
