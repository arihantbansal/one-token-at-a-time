# One token at a time

An unofficial illustrated guide to what happens when an AI model writes a reply: what the model computes for each token, how a GPU runs that work, and how a server shares it among many people. It is written for programmers who use AI every day and have never looked inside a model or a GPU.

**[Read the guide](https://one-token-at-a-time.vercel.app)**

Eight NVIDIA H200 GPUs have enough arithmetic to write about 94,000 tokens a second, yet for one person in a long conversation the ideal ceiling drops to about 390. Each chapter answers one question on the way from one number to the other, using public data from Meta's Muse Spark Open and the [Open Kernel Challenge](https://openkernelchallenge.dev/). The guide is not affiliated with Meta or the challenge, and it explains general techniques, never contest entries or recipes.

| #   | Chapter                | Question                                           |
| --- | ---------------------- | -------------------------------------------------- |
| 0   | One token at a time    | Where does the time go?                            |
| 1   | One pass               | What does one pass compute?                        |
| 2   | Remembering            | How does the model remember the conversation?      |
| 3   | Experts                | Why read only 42 of 816 billion weights?           |
| 4   | Inside the chip        | What is inside a GPU?                              |
| 5   | A kernel               | What does a kernel do?                             |
| 6   | A chain of kernels     | What is a pass to the GPU?                         |
| 7   | Reading the cache      | How does the chip read a long conversation?        |
| 8   | Many people            | How can one server answer 32 people?               |
| 9   | Reading the prompt     | Why is there a pause before the first word?        |
| 10  | Where the speed went   | How much of the arithmetic does a server win back? |
| A   | The challenge, decoded | What was the Open Kernel Challenge asking?         |

## Run locally

With the Node version in [`.node-version`](.node-version) and Bun:

```sh
bun install --frozen-lockfile
bun run dev
```

| Command            | What it does                                                                    |
| ------------------ | ------------------------------------------------------------------------------- |
| `bun run check`    | Type checks, Biome and unit tests.                                              |
| `bun run build`    | Builds `dist/` and checks every local link, ID and control target.              |
| `bun run verify`   | Both of the above. Run it before committing.                                    |
| `bun run snapshot` | Refreshes `src/data/challenge.json` from the challenge's API. Review the diff.  |

## Contributing

Corrections are welcome as issues or pull requests. [`AGENTS.md`](AGENTS.md) covers where things live and how the guide is written; [`PLAN.md`](PLAN.md) records the argument and the chapter structure.

### Check the Triton kernels

The four kernels shown in the guide are extracted from the pages, run under Triton's CPU interpreter against float64 references and compiled for the H200 (`sm_90`). Run this after changing any kernel. It needs Linux but no GPU; on a Mac, Docker or OrbStack provides the Linux:

```sh
bun scripts/extract-kernels.ts &&
  docker run --rm -v "$PWD":/guide:ro -w /guide python:3.12-slim sh -c \
    'pip install -q -r scripts/requirements-kernels.txt &&
      python scripts/verify-kernels.py interpret && python scripts/verify-kernels.py compile'
```

On Linux without Docker, install `scripts/requirements-kernels.txt` into a Python 3.12 environment and run the two `verify-kernels.py` commands directly.

## Deploy

The site is static, on Vercel; [`vercel.json`](vercel.json) runs `bun run verify` as the build. From a checkout, run `vercel link --project one-token-at-a-time` once, then:

```sh
vercel build --prod --yes && vercel deploy --prebuilt --prod
```

## Credits

- **Departure Mono** by Helena Zhang, under the [SIL Open Font License](public/fonts/DepartureMono-LICENSE.txt).
- **Source Serif 4** by Adobe, under the SIL Open Font License.
- Benchmark specifications and timings from the [Open Kernel Challenge](https://openkernelchallenge.dev/).
