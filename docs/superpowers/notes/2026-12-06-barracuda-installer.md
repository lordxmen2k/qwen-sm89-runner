# The unattended installer: what was run and what it did

Date: 2026-12-07 (the installer was written on 2026-12-06 and first run on
2026-12-07). Machine: Windows 11, PowerShell 5.1 for the runs below, an
NVIDIA GeForce RTX 4070 SUPER.

Everything in this note was run. Nothing here is a description of what the
installer is supposed to do.

## What was installed

| | |
|---|---|
| Executable | `C:\Users\netge\AppData\Local\Programs\Barracuda\barracuda.exe` |
| Launcher | `C:\Users\netge\AppData\Local\Programs\Barracuda\barracuda.cmd` |
| Start-menu shortcut | `Barracuda.lnk` in the user's Programs folder — created |
| Log | `C:\Users\netge\AppData\Local\Barracuda\install.log` |
| Model | `G:\models\Qwen3-0.6B-IQ4_XS.gguf` (already on the machine; never transferred again) |
| Version line | `Barracuda AI Systems Accelerator 0.1.0 (build 2026-12-07T05:16:32Z, commit 4b6fbfc-dirty)` |

The version line reads `-dirty` because the tree held uncommitted work when the
binary was built. That is the build script telling the truth, not a defect.

## The commands and their exit codes

All four were run from `G:\Projects\qwen-sm89-runner`, with no input of any
kind after the command started.

| # | Command | Exit |
|---|---|---|
| 1 | `powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model G:\models\Qwen3-0.6B-IQ4_XS.gguf` | 0 |
| 2 | `powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF` | 0 |
| 3 | `powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf` | 0 |
| 4 | `powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF:does-not-exist.gguf` | 5 |

Run 1 was made after `cargo clean -p barracuda`, so the installer had to
compile the package: the log holds `Compiling barracuda v0.1.0`,
`Compiling trace v0.1.0`, `Compiling qwen-sm89-runner v0.1.0` and
`Finished \`release\` profile [optimized] target(s) in 6.85s`. A run whose build
is cached cannot show that the build step works.

Runs 2 and 3 resolved to `G:\models\Qwen3-0.6B-IQ4_XS.gguf`. The log of run 3
holds one line of output from the fetch — the path — and no transfer at all, so
the file that was already on the machine was not downloaded a second time.

Run 4 refused, as it must:

```
downloading https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/does-not-exist.gguf
        into G:\models\does-not-exist.gguf
curl: (22) The requested URL returned error: 404
barracuda: the model reference unsloth/Qwen3-0.6B-GGUF:does-not-exist.gguf was refused: download failed: curl exited with exit code: 22 for https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/does-not-exist.gguf

The installation did not complete.
The model could not be resolved or transferred (exit 3).
```

The installer exits 5; the `fetch` mode it called exits 3.

## The probe, as the installer printed it

```
gpu 0 NVIDIA GeForce RTX 4070 SUPER (sm_89) total 12282 MiB free 7893 MiB | cpu 28 logical cores, 20 physical, 32489 MiB total RAM
```

The free memory differs from run to run — 7856 MiB, 7893 MiB, 7891 MiB — because
it is read at the moment of the probe. That is a measurement, not a constant.

## The legal lines, as the installer printed them

```
Barracuda AI Systems Accelerator
DIVISION LINE — to be supplied by the owner; no substitute may be invented
© 2026 Tico Internet LLC. All rights reserved.
Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
Barracuda AI Systems Accelerator 0.1.0 (build 2026-12-07T05:16:32Z, commit 4b6fbfc-dirty)
barracuda: these lines are still placeholders: division line
```

and, after them:

```
RELEASE GATE: not passed. A legal line is still a placeholder, as printed above.
The installation succeeded; a release may not be packaged until the owner supplies the text.
```

`legal-check` exits 6 while the division line is a placeholder. The installation
succeeds; packaging a release does not.

## The defect this run found

The first run of the installer failed with exit 1 on a machine that satisfies
every requirement the installer states, including its own minimum of
PowerShell 5.1:

```
cargo.exe :    Compiling barracuda v0.1.0 (G:\Projects\qwen-sm89-runner\crates\barracuda)
At G:\Projects\qwen-sm89-runner\install.ps1:93 char:16
    CategoryInfo          : NotSpecified: (   Compiling ba...ates\barracuda):String) [], RemoteException
    FullyQualifiedErrorId : NativeCommandError
```

Windows PowerShell turns every stderr line of a native command into an error
record, and the script's `$ErrorActionPreference = 'Stop'` ends the script on
the first one. cargo writes its progress to stderr, so **any build that compiles
anything failed the installation**, and a cached build — which prints nothing —
passed. The bug could only be seen by running the installer with a clean
package, which is what the plan's Step 2 asks for and what had not been done.

The fix is one helper, `Invoke-Native`, used by every native call of the script
(the build, the fetch, the probe and the legal check). It lowers the preference
for the duration of the call, restores it afterwards, and flattens the error
records to the text they carry. The exit code of the command, and not the noise
on its stderr, decides what happens next.

A second defect came out of the same fix: the merged stderr was rendered as a
decorated error record, so the summary of the legal lines showed a script
position and a `NativeCommandError` id in the middle of the product's own legal
text. Flattening the records removed it; the summary above is the output after
the fix.

## What was not verified

- The installer was not run on a machine without a GPU, without cargo, or with
  a toolchain other than `x86_64-pc-windows-msvc`. The three refusals it has
  for those cases are in the script and were not exercised.
- It was not run with `BARRACUDA_HOME` or `BARRACUDA_MODELS_DIR` set, so those
  two overrides are untested.
- It was not run under PowerShell 7. Every run above was Windows PowerShell 5.1,
  the version the installer declares as its minimum.
- A model that has to be downloaded was not exercised: the model was already on
  the machine. Run 4 shows the download path failing loudly, not succeeding.
