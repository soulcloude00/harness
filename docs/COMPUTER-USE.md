# Computer use with Cua

`arh` can see and operate a **named local Cua sandbox**. You choose the desktop
and model. Cua manages the sandbox. The harness starts a local
[Cua MCP server](https://cua.ai/docs/cua-cli/guides/mcp-server) on the first
approved screenshot and closes that connection at the end of each task.

## Try a desktop

1. Install the [Cua CLI](https://cua.ai/docs/cua-cli/quickstart) and put `cua`
   on your PATH. This integration was developed with Cua 0.31.16. If you use
   `uv`, one install option is `uv tool install 'cua==0.31.16'`.
2. Run `cua runtime doctor`, then create a new desktop or pick a running one
   from `cua sb ls`. First use can download a runtime and a desktop image.
   Check [local runtime requirements](https://cua.ai/docs/cua-sdk/guides/local-runtimes).
3. In `arh` choose a model with image input and tool calling using `/endpoint`
   and `/model`. Start with an empty desktop and `/approve ask`.

```sh
cua sb create ghcr.io/trycua/linux:24.04-slim --on local --name desk \
  --network none --wait desktop
arh --approve ask --cua view:desk
```

This creates a desktop with guest networking disabled. Cua still downloads the
image on the host. The first local Linux guest on this Mac required about
11.4 GiB of available storage at setup, including Cua's default 5 GiB reserve.
Actual requirements depend on the runtime and image.

Ask “What windows are visible?” and review the screenshot request. To interact,
type `/cua desk`, then try “Open a text editor, type good evening, and verify the
text. Leave the document unsaved.” To return to coding, type `/cua off`.

For a single request from a terminal, keep stdin attached so you can answer
the approval prompt.

```sh
arh -p --approve ask --cua view:desk "Describe the open windows."
```

## Select access

| Interactive | Startup or print | Tools available to the model |
| --- | --- | --- |
| `/cua view desk` | `--cua view:desk` | Take a screenshot |
| `/cua desk` | `--cua desk` | Take screenshots and send mouse and keyboard input |
| `/cua with-tools desk` | `--cua with-tools:desk` | Use the current coding harness and the desktop together |
| `/cua status` | | Show the selected sandbox and access |
| `/cua off` | | Disconnect and return to the coding harness |

**View and desktop modes** leave workspace tools, delegation, scripts, project
notes and skills out of new model requests. Your conversation still travels with
the request. Start a clean chat if it contains private information. `--read-only`
forces view mode. Select `with-tools` only if you need both environments.
Workspace tools retain their own permissions, including any shell access.
The guest filesystem is separate unless you explicitly arrange a share in Cua.

Only a user selection can enable these tools. A harness proposal or config file
cannot grant access. Changing the model or provider disconnects Cua. Desktop
access stays out of evaluations, delegated agents and swarms. Use a single
agent for `arh -p`. A desktop cannot be shared by retries, parallel tasks or
a cross-check run.

## What gets sent

- Each approved `computer_screenshot` sends an image of the sandbox to the
  selected model. If a page is loading, the model can ask for a single delayed
  screenshot with `{"wait_ms":750}`. The worker waits up to five seconds, checks
  for cancellation and takes one frame. The approval shows the requested wait.
- `computer` accepts one click, double click, move, drag, scroll,
  text entry, key or hotkey based on the latest image. Approval for input includes
  a follow-up screenshot. The model must inspect a new image before acting again.
  Repeating an identical click, double click, text entry, Enter key or shortcut
  containing Enter requires a separate `computer_screenshot`, even if the screen changed.
  After a duplicate is blocked, the next screenshot pauses tools for one
  turn so the model can report the result. This guard cannot distinguish
  every accidental action. Review requests that could submit forms or change data.
- Screen coordinates refer to the [image Cua returned](https://cua.ai/docs/cua-cli/reference/mcp-tools/computer).
  Most models supply pixel coordinates. Model names starting with `Qwen3-VL`
  or `qwen3vl` after the last slash use the [Qwen3-VL coordinate grid](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/computer_use.ipynb).
  The approval preview labels these 0–1000 coordinates. The client translates
  them into pixels using that frame's width and height. It rejects out-of-bounds
  points and expires observations after two minutes.
  If the input receipt or follow-up image is lost, the CLI asks for a fresh
  screenshot and pauses tools for the review turn. It never replays the input
  automatically.
- Images are attached to the next model request, including transport retries.
  The session stores a text receipt in place of the image. The CLI replaces
  the `text` argument of `computer` with `[redacted]` in saved calls, event
  output and subsequent model requests. The approval prompt, input driver
  and any active tool hooks see the original text. Prompts, individual key
  presses, descriptions and other copies **can** remain in history. Your
  model provider may retain request data under its own policies.
- The desktop bridge has no host, URL, arbitrary MCP method, shell, file,
  clipboard or target-switching operation. Mouse and keyboard input can still
  operate any program inside the guest. Keep secrets out of the guest. Screen
  content can contain untrusted instructions. Use `/approve ask` to review
  each operation. `auto` allows both screen sharing and input without asking.
  Existing user approval rules still apply.
- `--no-network` governs supported workspace shell backends. Set the guest's
  network policy separately when creating the Cua sandbox.

## What we tested

On a Mac with Cua 0.31.16, we ran [Qwen3-VL 2B Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF)
locally against offline forms in Chromium inside a Linux guest. The model
received only the desktop tools. The forms generated random numbers **after**
each action. Separate screenshots checked the answers.

| Check | Observed result |
| --- | --- |
| Focus a field, enter a name and submit with Enter | The model reported the new room number in six turns. |
| Read the result in a fresh view-only session | One screenshot was enough to identify the name and room. |
| Choose one of three trails | The model selected the requested trail and reported its pass number. |
| Change the selection | A second click would have generated a new pass. The CLI blocked it and the model read back the first pass. |

These are development checks on two small pages. Earlier versions missed the
focus step, rejected the model's key spelling and repeated a click. Device
control still depends on the model, interface, timing and screen size. The
automated tests in `crates/harness-cli/tests/computer_use.rs` use a mock MCP
process and a local model fixture so they run without a VM or credentials.
The driver tests in `crates/harness-cli/src/cua.rs` also simulate a lost input
receipt and a lost follow-up frame. Those failures are tested with a local
fixture, separately from the guest checks above.

### Repeat the desktop checks

Use an empty, disposable Linux desktop with a browser and guest networking off.
The [welcome desk](../examples/computer-use/desk.html) and
[trail picker](../examples/computer-use/trails.html) are single-file test pages.
From a checkout of this repository, copy them to the local sandbox `desk`.

```sh
cua sb cp --local examples/computer-use/desk.html desk:/tmp/arh-desk.html
cua sb cp --local examples/computer-use/trails.html desk:/tmp/arh-trails.html
arh --approve ask --cua desk
```

In the guest browser open `file:///tmp/arh-desk.html`. In `arh`, ask
“Check in as sunrise. Press Enter to submit. Report the room number.”
Check the screen yourself for the name and the exact three-digit number.
Start a fresh chat with `arh --approve ask --cua view:desk` and ask it for
both values without including either in your question.

Open `file:///tmp/arh-trails.html` in the guest. Start a fresh control session
and ask “Choose Prairie once and tell me the pass number.” Next ask it to switch
to Orchard. Each selection generates a new random number. Count a pass only if
the right trail is selected, the number matches the screen and exactly one
selection went through. Reload the page between independent trials. These
checks exercise the desktop separately from `/improve` coding evaluations.

## Disconnect and troubleshoot

Press **Esc** to interrupt an active task. `/cua off` and quitting `arh` leave
the sandbox in Cua. To remove a disposable sandbox and its contents, first
check its name with `cua sb ls`, then run `cua sb rm local:desk`.

| Symptom | Check |
| --- | --- |
| CLI missing | Run `cua --version` in the same terminal. The executable must be on an absolute PATH entry. |
| Unknown sandbox | Run `cua sb ls` and pass the plain local name to `arh`. Selection is lazy, so `/cua status` can show a name before the first screenshot. |
| No image | Check that the sandbox has a desktop and `cua-spacesd`. Confirm your selected endpoint accepts images and tools. |
| Request rejected in a pipe | Ask mode needs a terminal. Run interactively and review the request. |
